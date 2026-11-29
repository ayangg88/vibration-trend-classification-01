# Vibration Trend Classification and Onset Estimation

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Rank](https://make.fun/badge/ayangg88/vibration-trend-classification-01/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Reward](https://make.fun/badge/ayangg88/vibration-trend-classification-01/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

make.fun referral code: ye9vf8mj

Entry for the make.fun bounty
`u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`: given a
series of vibration amplitudes over time, decide whether the baseline
shows a sustained rise, a step to a higher plateau, a spike that
recovers, no change, or too little data — and estimate the onset time
of the change. Python 3.13 stdlib only, deterministic, ~0.05 s per dev
case and ~0.35 s for a 30,000-reading case (cap 1.2 s).

## Approach (`main.py`, all in log space)

1. **Floor / active split.** Inactive periods log low floor readings far
   below the operating level. The largest gap in the sorted log-values
   separates the floor cluster from the active readings — but only when
   the split is trusted as floor (the low cluster is interleaved in
   time, drifts, or the active tail is too short to be a confirmed
   step). A genuine huge step is never cut as floor: a small upper
   cluster only counts as floor if it persists to the end of the
   series, and a single spike creates too few alternating runs to pass
   the interleaving test.
2. **Rules A / B.** Fewer than 15 active readings, or an active span
   under 14 days, gives `insufficient_data` regardless of shape
   (glitches during active periods still count).
3. **Glitch removal.** An isolated reading far from the medians on both
   sides is dropped for change detection (a reading on a rising or
   falling slope, or one whose value recurs, is kept). Glitch
   timestamps are kept for rules A / B.
4. **Change-point scan.** Mean levels of adjacent windows at two
   scales, verified by a shift of the dominant level **and** of the top
   level — a real change moves both, while a drifting mix of recurring
   operating levels moves only the dominant level — with the low level
   required to move too when it is informative on both sides, plus the
   confirmation counts/spans (≥6 readings before onset spanning ≥10
   days, ≥7 at/after onset spanning ≥14 days). A short spike is
   verified separately: its peak must clear the highest level seen at
   least 7 days before the split while the late post window is back
   near the pre level.
5. **Typing.** From the post-onset trajectory on the rolling upper
   level (immune to mix drift): still rising → `sustained_rise`;
   elevated then recovered → `spike_recovery`; flat at a higher level
   → `step_stable`. A brief decaying elevation is a restart transient,
   not a spike.
6. **Rule C.** A clear new departure confined to the last 2–5 active
   readings, too short to confirm, gives `insufficient_data`.
7. **Onsets.** Step / spike: the 50% crossing of the smoothed series.
   Rise: the kink of a constant-then-linear fit, located on both the
   raw series and the rolling upper-level series and averaged.

## Local grade

8/8 dev cases pass with the reference checker (onsets within tolerance:
dev-1 43.65 vs 42.09, dev-4 73.94 vs 74.09, dev-6 50.97 vs 50.99,
dev-7 38.67 vs 38.99). A 60-case synthetic stress suite (mixtures,
floor, glitches, gaps, transients, cycles) passes 40/60; the remaining
misses are mostly onset errors on accelerating / two-slope rises, whose
kink is only weakly identified.
