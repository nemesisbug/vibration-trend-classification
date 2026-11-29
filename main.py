#!/usr/bin/env python3
"""Vibration Trend Classification and Onset Estimation.

Reads one irregularly sampled vibration series per case (UTF-8 JSON line
with keys ``timestamps`` and ``values``) from MAKEFUN_INPUT_DIR (default
``/input``) and writes one UTF-8 JSON line with keys ``label`` and
``onset_time`` per case to MAKEFUN_OUTPUT_DIR (default ``/output``),
using the same file stem.

Method (all in log10 amplitude, where level shifts are multiplicative):
  1. Inactive floor readings are separated from active readings with a
     1-D two-means split on log values, accepted only when the lower
     cluster is far below the upper one, tight, and either tiny in
     absolute terms or temporally mixed with the active readings (so a
     genuine low pre-step level is never mistaken for floor). Readings
     at most 0.15 and under a tenth of the series median are floor too.
  2. Isolated sensor glitches are flagged against a rolling neighbour
     median; they still count as active readings for the data rules,
     but never move a level estimate.
  3. A rolling-median smooth of the active, de-glitched series gives
     the baseline, the end level and the peak level. Insufficient-data
     rules A (fewer than 15 active readings) and B (active span under
     14 days) are applied first, then rule C (a 2-5 reading elevated
     tail whose midpoint condition is under 7 days).
  4. A change is a step, a rise, or a spike: a spike has recovered at
     least half of its peak elevation by the end; a rise keeps climbing
     after onset (early-post vs late-post level plus a positive slope);
     otherwise it is a step. Onsets come from robust fits -- a
     two-level step fit in log space, a hockey-stick fit in linear
     value space for rises (the kink is sharp there), and the first
     crossing of half the peak height for spikes -- refined to the
     midpoint between the last baseline-consistent reading and the
     first clearly changed reading.
  5. A change is only reported when it is confirmed: at least 6 active
     readings strictly before onset spanning at least 10 days, and at
     least 7 at or after onset spanning at least 14 days. An
     unconfirmed early departure is no_change; an unconfirmed late
     departure is insufficient_data.

Pure Python 3.13 standard library, deterministic, and fast (about
0.3 s for 30,000 readings, well inside the 1.2 s cap per case).
"""

import json
import math
import os
import statistics
import sys

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)


def med(xs):
    return statistics.median(xs)


def pct(sorted_xs, q):
    if not sorted_xs:
        return 0.0
    i = min(len(sorted_xs) - 1, max(0, int(q * len(sorted_xs))))
    return sorted_xs[i]


# ---------------------------------------------------------------- floor


def detect_floor(ts, vs):
    """Indices of inactive floor readings (empty set when there is none)."""
    logs = [math.log10(v) if v > 0 else -99.0 for v in vs]
    n = len(vs)
    if n < 4:
        return set()
    lo = pct(sorted(logs), 0.10)
    hi = pct(sorted(logs), 0.90)
    if hi - lo < 1e-9:
        return set()
    c0, c1 = lo, hi
    for _ in range(30):
        g0, g1 = [], []
        for x in logs:
            (g0 if abs(x - c0) <= abs(x - c1) else g1).append(x)
        if not g0 or not g1:
            break
        n0, n1 = sum(g0) / len(g0), sum(g1) / len(g1)
        if abs(n0 - c0) < 1e-12 and abs(n1 - c1) < 1e-12:
            c0, c1 = n0, n1
            break
        c0, c1 = n0, n1
    if c0 > c1:
        c0, c1 = c1, c0
    lower = [i for i, x in enumerate(logs) if abs(x - c0) <= abs(x - c1)]
    lset = set(lower)
    upper = [i for i in range(len(logs)) if i not in lset]
    if len(lower) < 2 or not upper:
        return set()
    if c1 - c0 < 0.30:
        return set()
    lmax = max(vs[i] for i in lower)
    umed = med([vs[i] for i in upper])
    if lmax >= 0.45 * umed:
        return set()
    if statistics.pstdev([logs[i] for i in lower]) > 0.30:
        return set()
    t0, t1 = ts[0], ts[-1]
    span = t1 - t0
    mixed = (any(ts[i] < t0 + span / 3 for i in lower)
             and any(ts[i] > t1 - span / 3 for i in lower))
    if lmax <= 0.25 or (mixed and len(lower) <= 0.60 * n):
        return set(lower)
    return set()


# ---------------------------------------------------------------- glitches


def detect_glitches(act):
    """Positions in ``act`` (list of (t, logv)) that are isolated glitches."""
    n = len(act)
    bad = set()
    for i in range(n):
        lo = max(0, i - 6)
        hi = min(n, i + 7)
        neigh = [act[j][1] for j in range(lo, hi) if j != i]
        if len(neigh) < 4:
            continue
        m = med(neigh)
        if abs(act[i][1] - m) <= 0.40:
            continue
        # Isolated only: both immediate neighbours must agree with the
        # neighbourhood median, so a real step edge is never flagged.
        ok = True
        for j in (i - 1, i + 1):
            if 0 <= j < n and abs(act[j][1] - m) > 0.25:
                ok = False
        if ok:
            bad.add(i)
    return bad


def smooth(vals, w=9):
    n = len(vals)
    out = []
    h = w // 2
    for i in range(n):
        out.append(med(vals[max(0, i - h):min(n, i + h + 1)]))
    return out


# ---------------------------------------------------------------- rules


def confirm(act, onset):
    """Confirmed-change minimums: 6+ readings strictly before onset
    spanning 10+ days, 7+ at/after onset spanning 14+ days."""
    pre = [t for t, _ in act if t < onset]
    post = [t for t, _ in act if t >= onset]
    if len(pre) < 6:
        return False, "pre-count"
    if pre[-1] - pre[0] < 10:
        return False, "pre-span"
    if len(post) < 7:
        return False, "post-count"
    if post[-1] - post[0] < 14:
        return False, "post-span"
    return True, ""


def check_rule_c(act, gl, base, sigma):
    """Rule C: a clear upward departure only at the very end with 2-5
    elevated active readings (glitches excluded), where the last active
    time minus the midpoint between the last pre-departure active time
    and the first elevated tail time is under 7 days. Timestamps come
    from the full active set, before glitch removal."""
    clean = [a for i, a in enumerate(act) if i not in gl]
    if len(clean) < 3:
        return False
    thr_e = base + max(0.05, 3 * sigma)
    k = 0
    for _, v in reversed(clean):
        if v > thr_e:
            k += 1
        else:
            break
    if k < 2 or k > 5:
        return False
    tail = clean[-k:]
    if med([v for _, v in tail]) <= thr_e:
        return False
    pre_tail = clean[:-k]
    if not pre_tail:
        return False
    if med([v for _, v in pre_tail[-5:]]) > thr_e:
        return False
    t_tail_first = tail[0][0]
    prev = [t for t, _ in act if t < t_tail_first]
    if not prev:
        return False
    mid = (prev[-1] + t_tail_first) / 2
    return act[-1][0] - mid < 7


# ---------------------------------------------------------------- fits


def _loss_step(cv, ci, sample_idx):
    pre = [cv[i] for i in sample_idx if i <= ci]
    post = [cv[i] for i in sample_idx if i > ci]
    if len(pre) < 3 or len(post) < 3:
        return None
    b0 = med(pre)
    b1 = med(post)
    tot = 0.0
    for i in sample_idx:
        r = cv[i] - (b0 if i <= ci else b1)
        tot += min(r * r, 0.09)
    return tot, b0, b1


def fit_step(clean):
    """Best two-level split in log space. Returns (onset, b0, b1, ratio)
    where ratio is the step-model loss over the flat-model loss, or
    None when no upward step fits. Onset is refined to the midpoint
    between the last baseline-consistent reading and the first clearly
    changed reading."""
    ct = [t for t, _ in clean]
    cv = [v for _, v in clean]
    n = len(cv)
    if n < 12:
        return None
    stride = max(1, n // 800)
    sample_idx = list(range(0, n, stride))
    step = max(1, (n - 10) // 60)
    cands = list(range(5, n - 5, step))
    best = None
    best_loss = None
    for ci in cands:
        r = _loss_step(cv, ci, sample_idx)
        if r is None:
            continue
        if best_loss is None or r[0] < best_loss:
            best_loss, best = r[0], ci
    if best is None:
        return None
    for ci in cands:
        r = _loss_step(cv, ci, sample_idx)
        if r is not None and r[0] <= best_loss * 1.005:
            best = ci
            break
    # Refine on the subsample at finer resolution (a full-data refine
    # over the whole neighbourhood is O(n^2) and blows the time cap).
    fstep = max(1, step // 10)
    lo = max(5, best - step)
    hi = min(n - 6, best + step)
    bl, bi = None, best
    for ci in range(lo, hi + 1, fstep):
        r = _loss_step(cv, ci, sample_idx)
        if r is None:
            continue
        if bl is None or r[0] < bl:
            bl, bi = r[0], ci
    ci = bi
    b0 = med(cv[:ci + 1])
    b1 = med(cv[ci + 1:])
    if b1 - b0 <= 0:
        return None
    flat = med(cv)
    flat_loss = sum(min((x - flat) ** 2, 0.09) for x in cv)
    step_loss = sum(min((x - (b0 if k <= ci else b1)) ** 2, 0.09)
                    for k, x in enumerate(cv))
    ratio = step_loss / flat_loss if flat_loss > 0 else 1.0
    thr_c = b0 + 0.5 * (b1 - b0)
    j = ci + 1
    while j < n and cv[j] <= thr_c:
        j += 1
    if j >= n:
        return ct[ci], b0, b1, ratio
    t_first = ct[j]
    k = j - 1
    while k >= 0 and abs(cv[k] - b0) > max(0.08, 0.25 * (b1 - b0)):
        k -= 1
    t_before = ct[k] if k >= 0 else ct[0]
    return (t_before + t_first) / 2, b0, b1, ratio


def _loss_rise(lv, ct, tau_i, sample_idx):
    pre = [lv[i] for i in sample_idx if i <= tau_i]
    post = [(ct[i], lv[i]) for i in sample_idx if i > tau_i]
    if len(pre) < 3 or len(post) < 3:
        return None
    b0 = med(pre)
    if b0 <= 0:
        return None
    tau = ct[tau_i]
    m = max(1, len(post) // 5)
    tail = post[-m:]
    s = (med([v for _, v in tail]) - b0) / max(
        1e-9, med([t for t, _ in tail]) - tau)
    if s <= 0:
        return None
    tot = 0.0
    for i in sample_idx:
        pred = b0 if i <= tau_i else b0 + s * (ct[i] - tau)
        r = (lv[i] - pred) / max(pred, 1e-9)
        tot += min(r * r, 0.09)
    return tot


def fit_rise(clean, onset_step):
    """Hockey-stick fit (flat, then linear rise) in linear value space
    with relative residuals: the kink is sharp there, while log space
    smears a slow rise. Returns the fitted onset time."""
    ct = [t for t, _ in clean]
    lv = [10 ** v for _, v in clean]
    n = len(lv)
    if n < 12:
        return onset_step
    stride = max(1, n // 800)
    sample_idx = list(range(0, n, stride))
    step = max(1, (n - 10) // 60)
    cands = list(range(5, n - 5, step))
    best = None
    best_loss = None
    for ci in cands:
        l = _loss_rise(lv, ct, ci, sample_idx)
        if l is None:
            continue
        if best_loss is None or l < best_loss:
            best_loss, best = l, ci
    if best is None:
        return onset_step
    for ci in cands:
        l = _loss_rise(lv, ct, ci, sample_idx)
        if l is not None and l <= best_loss * 1.005:
            best = ci
            break
    fstep = max(1, step // 10)
    lo = max(5, best - step)
    hi = min(n - 6, best + step)
    bl, bi = None, best
    for ci in range(lo, hi + 1, fstep):
        l = _loss_rise(lv, ct, ci, sample_idx)
        if l is None:
            continue
        if bl is None or l < bl:
            bl, bi = l, ci
    return ct[bi]


def spike_onset(clean, sm, base, peak):
    ct = [t for t, _ in clean]
    thr = base + 0.5 * (peak - base)
    idx = next((i for i, s in enumerate(sm) if s > thr), None)
    if idx is None:
        return ct[0]
    j = idx - 1
    while j >= 0 and abs(clean[j][1] - base) > 0.25:
        j -= 1
    t_before = clean[j][0] if j >= 0 else ct[0]
    return (t_before + ct[idx]) / 2


# ---------------------------------------------------------------- classify


def classify(ts, vs):
    """Return (label, onset_time or None)."""
    floor = detect_floor(ts, vs)
    mall = med(vs)
    for i, v in enumerate(vs):
        if v <= 0.15 and v < 0.10 * mall:
            floor.add(i)
    act = [(ts[i], math.log10(vs[i]) if vs[i] > 0 else -99.0)
           for i in range(len(ts)) if i not in floor]
    n = len(act)
    if n < 15:
        return "insufficient_data", None
    span = act[-1][0] - act[0][0]
    if span < 14:
        return "insufficient_data", None
    gl = detect_glitches(act)
    clean = [a for i, a in enumerate(act) if i not in gl]
    ct = [a[0] for a in clean]
    cv = [a[1] for a in clean]
    sm = smooth(cv)
    res = [abs(a - b) for a, b in zip(cv, sm)]
    sigma = max(0.015, 1.4826 * med(res) if res else 0.03)
    t0, t1 = ct[0], ct[-1]
    sp = t1 - t0
    first = [s for t, s in zip(ct, sm) if t <= t0 + 0.20 * sp]
    last = [s for t, s in zip(ct, sm) if t >= t1 - 0.20 * sp]
    if not first or not last:
        return "no_change", None
    base = pct(sorted(first), 0.35)
    lend = pct(sorted(last), 0.65)
    lmax = max(sm)
    thr = max(0.05, 3.5 * 1.2533 * sigma * math.sqrt(2.0 / max(5, len(first))))
    shift_end = lend - base
    shift_max = lmax - base

    onset_step = None
    rescued = False
    if shift_end < thr and shift_max < max(thr, 0.09):
        # Small steps hide under the first/last-window threshold when a
        # transient or a cycle lifts the early window: rescue them with
        # the step fit, which must be both sizeable and clearly better
        # than a flat model.
        r = fit_step(clean)
        if r is not None:
            onset_step, b0, b1, ratio = r
            if abs(b1 - b0) >= 0.08 and ratio < 0.8:
                rescued = True
        if not rescued:
            if check_rule_c(act, gl, base, sigma):
                return "insufficient_data", None
            return "no_change", None

    # Spike? The end level has recovered at least half of the peak
    # elevation, and the peak is multi-reading and multi-day.
    if shift_max >= max(thr, 0.09):
        rec = (lmax - lend) / shift_max if shift_max > 0 else 0.0
        if rec >= 0.5:
            preg = [(t, v) for t, v in zip(ct, sm)
                    if v > base + 0.5 * shift_max]
            if len(preg) >= 4 and preg[-1][0] - preg[0][0] >= 2.0:
                onset = spike_onset(clean, sm, base, lmax)
                ok, why = confirm(act, onset)
                if ok:
                    return "spike_recovery", onset
                if check_rule_c(act, gl, base, sigma):
                    return "insufficient_data", None
                if why.startswith("pre"):
                    return "no_change", None
                return "insufficient_data", None

    if onset_step is None:
        r = fit_step(clean)
        if r is None:
            return "no_change", None
        onset_step, b0, b1, ratio = r
    post = [(t, s) for t, s in zip(ct, sm) if t >= onset_step]
    if len(post) < 7:
        if check_rule_c(act, gl, base, sigma):
            return "insufficient_data", None
        return "no_change", None
    pt0, pt1 = post[0][0], post[-1][0]
    pspan = pt1 - pt0
    early = [s for t, s in post if pt0 + 0.10 * pspan <= t <= pt0 + 0.35 * pspan]
    late = [s for t, s in post if t >= pt0 + 0.75 * pspan]
    early_v = med(early) if early else med([s for _, s in post[:max(1, len(post) // 3)]])
    late_v = med(late) if late else med([s for _, s in post[-max(1, len(post) // 3):]])
    px = [t for t, _ in post if t >= pt0 + 0.10 * pspan]
    py = [s for t, s in post if t >= pt0 + 0.10 * pspan]
    slope = 0.0
    if len(px) >= 4:
        mx = sum(px) / len(px)
        my = sum(py) / len(py)
        den = sum((a - mx) ** 2 for a in px)
        if den > 0:
            slope = sum((a - mx) * (b - my) for a, b in zip(px, py)) / den
    if (late_v - early_v) > 0.06 and slope * pspan > 0.10:
        onset = fit_rise(clean, onset_step)
        label = "sustained_rise"
    else:
        onset = onset_step
        label = "step_stable"
    ok, why = confirm(act, onset)
    if not ok:
        if check_rule_c(act, gl, base, sigma):
            return "insufficient_data", None
        if why.startswith("pre"):
            return "no_change", None
        return "insufficient_data", None
    return label, onset


# ---------------------------------------------------------------- harness


def solve_case(data):
    ts = data["timestamps"]
    vs = data["values"]
    label, onset = classify(ts, vs)
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None:
            onset = ts[0]
        onset = min(max(float(onset), float(ts[0])), float(ts[-1]))
    else:
        onset = None
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, stem + ".out")
        try:
            with open(in_path, "r", encoding="utf-8") as fh:
                data = json.loads(fh.read())
            result = solve_case(data)
        except Exception:
            result = {"label": "insufficient_data", "onset_time": None}
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(result, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
