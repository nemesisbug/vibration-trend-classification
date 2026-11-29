[![Vibration Trend Classification and Onset Estimation](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/nemesisbug/vibration-trend-classification/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/nemesisbug/vibration-trend-classification/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

# Vibration Trend Classification and Onset Estimation

Entry for the [make.fun bounty](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08): read an irregularly sampled vibration series, classify its underlying trend, and estimate when its baseline changed.

## What it does

`main.py` (pure Python 3.13 standard library, no dependencies) reads a
UTF-8 JSON line with `timestamps` and `values` from
`MAKEFUN_INPUT_DIR` (default `/input`) and writes a UTF-8 JSON line with
`label` and `onset_time` to `MAKEFUN_OUTPUT_DIR` (default `/output`).

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`.

## Method

All level work happens in log10 amplitude, where level shifts are
multiplicative:

1. **Inactive floor readings** are separated from active readings with a
   1-D two-means split on log values, accepted only when the lower cluster
   is far below the upper one, tight, and either tiny in absolute terms
   or temporally mixed with the active readings — so a genuine low
   pre-step level is never mistaken for floor.
2. **Isolated sensor glitches** are flagged against a rolling neighbour
   median. They still count as active readings for the data rules, but
   never move a level estimate.
3. A **rolling-median smooth** of the active, de-glitched series gives the
   baseline, the end level and the peak level. Insufficient-data rules A
   (fewer than 15 active readings) and B (active span under 14 days) are
   applied first, then rule C (a 2–5 reading elevated tail whose midpoint
   condition is under 7 days).
4. **Shape**: a spike has recovered at least half of its peak elevation by
   the end; a rise keeps climbing after onset (early-post vs late-post
   level plus a positive slope); otherwise it is a step. Onsets come from
   robust fits — a two-level step fit in log space, a hockey-stick fit in
   linear value space for rises (the kink is sharp there), and the first
   crossing of half the peak height for spikes — refined to the midpoint
   between the last baseline-consistent reading and the first clearly
   changed reading.
5. A change is only reported when it is **confirmed**: at least 6 active
   readings strictly before onset spanning at least 10 days, and at least
   7 at or after onset spanning at least 14 days.

## Verification

Run against the kit's 8 public examples (from the kit directory):

```sh
mkdir -p /tmp/vib-in /tmp/vib-out
cp <kit>/examples/input/*.in /tmp/vib-in/   # dev-1.in .. dev-8.in
MAKEFUN_INPUT_DIR=/tmp/vib-in MAKEFUN_OUTPUT_DIR=/tmp/vib-out python3 main.py
for f in /tmp/vib-out/*.out; do echo "$f: $(cat $f)"; done
# Compare against the accepted answers in <kit>/examples/reference/dev-*.out
```

Result: **8/8 public examples correct** (label + onset within tolerance),
including the small 23% step (dev-4), the spike with a 40-day reading gap
(dev-7), and the active-span rule-B case (dev-3). Two runs produce
byte-identical outputs. Runtime is about 0.3 s for 30,000 readings, well
inside the 1.2 s cap per case.

## License

MIT — see [LICENSE](LICENSE).
