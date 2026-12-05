# Experiment log

Newest entry on top. One entry per experiment (a group of runs answering one question).
Template: `.claude/skills/report-results/templates/experiment-entry.md`.

<!-- entries below -->
## 2026-12-05: Final p0.15 numbers: pairs 100-199 + 300-399, seeds 0+1 (p015-more-pairs, job B)

**What ran.** Job B: 1,400 episodes at p0.15 on fresh pairs 300-399 (det mean; mix and flow x {mean, mean+std, CVaR_0.25}), seed-0 and seed-1 weights
(the same files main-s0 / main-s1 evaluated). Submitted 2026-12-03 16:15 at peak; ran 16:17-19:50, `done; failed phases: none`; pulled 2026-12-05.
**Checks:** VERIFY PASS on job B (by seed: 14 cells; pooled: 7 cells) and on all three runs together (21 cells, 4,900 episodes). Every paired number
below was recomputed by separate code: PASS. Kick rates overlap across cells (0.121-0.126 per step).

**As planned (fac1fc3): the final p0.15 numbers pool all pairs and both seeds and are reported whatever they show.** Each cell: 200 pairs x 2 seeds = 400
episodes; 95% CI = bootstrap over the 200 pairs. One training run per seed, so the CI does not include training-run variation. The earlier pairs-100-199
numbers and the pre-registered seeds 0+1 number (+0.04 [-0.04, +0.12]) stay as reported. Tables: `results/final-p015/tables.md`.

| head | score | success % [CI] | worst-10% cost [CI] |
|---|---|---|---|
| det | mean | 44.2 [38.8, 49.8] | 376.1 [351.5, 398.6] |
| mix | mean | 47.0 [41.5, 52.5] | 384.5 [359.2, 407.1] |
| mix | mean+std | 44.8 [39.5, 50.2] | 380.7 [357.5, 400.7] |
| mix | CVaR_0.25 | 41.5 [36.2, 47.0] | 375.3 [354.0, 394.5] |
| flow | mean | 41.0 [36.0, 46.0] | 397.8 [374.6, 415.2] |
| flow | mean+std | 37.2 [32.2, 42.2] | 394.1 [373.1, 413.6] |
| flow | CVaR_0.25 | 35.5 [30.5, 40.8] | 396.3 [373.1, 417.5] |

| A - B (200 pairs, seeds 0+1) | change in success [CI] | change in worst-10% cost [CI] |
|---|---|---|
| **mix mean+std - det** (the pre-registered comparison) | **+0.005 [-0.048, +0.060]** | +4.6 [-16.5, +25.2] |
| mix mean - det (also mix's best score) | +0.028 [-0.020, +0.075] | +8.3 [-17.1, +31.5] |
| flow mean - det (also flow's best score) | -0.033 [-0.087, +0.022] | +21.7 [+3.6, +38.7] |
| mix CVaR - mean | -0.055 [-0.098, -0.015] | -9.1 [-28.0, +10.1] |
| flow CVaR - mean | -0.055 [-0.095, -0.018] | -1.6 [-10.7, +9.2] |

Pairs 300-399 alone: mix mean+std - det -0.030 [-0.095, +0.030]; mix mean - det +0.015 [-0.050, +0.080]; flow mean - det -0.025 [-0.105, +0.055].

**Verdicts at p0.15 (final).**
- **The pre-registered comparison, mix mean+std - det, over time:** +0.08 [-0.03, +0.19] (seed 0, pairs 100-199) -> +0.04 [-0.04, +0.12]
  (seeds 0+1, pairs 100-199) -> **+0.005 [-0.048, +0.060]** (seeds 0+1, all 200 pairs). The early lead regressed to zero.
- **H1, mix:** no advantage over det. mix mean+std is +0.5 points [-4.8, +6.0]; mix mean +2.8 [-2.0, +7.5].
- **H1, flow:** no advantage. Success -3.3 [-8.7, +2.2], and its worst-10% cost is higher than det's (+21.7 [+3.6, +38.7]).
- **H2:** not supported. CVaR lowers success by 5.5 points for both heads (CIs exclude 0), with no measurable gain in worst-10% cost.
  Same size on fresh pairs 300-399 alone (mix -0.055 [-0.110, +0.000], p ~ 0.06; flow -0.060 [-0.105, -0.015], p ~ 0.01): flow clears 0 there
  on its own, mix sits on 0. Recheck note (a separate 100,000-resample bootstrap, used only for p): approximate p 0.009 (mix), 0.005 (flow), all 200 pairs;
  both survive Holm over the five final comparisons (adjusted 0.034, 0.026), but not a correction over all 12 CVaR tests in the project
  (x12: 0.10, 0.06). Its own CI endpoints differ slightly from the tables (e.g. flow [-0.092, -0.018]); every CI quoted elsewhere is from
  `results/final-p015/tables.md`.
- With 200 pairs the paired CI is about +-0.05, so gaps of about 0.06 or more can show; none of the H1 gaps is that large.
- **Caveat:** each seed's heads were trained once, so the CIs cover pairs and episodes but not training-run variation.
- Figures: main H1/H2 figure `results/final-p015/figs/final_forest_success.png` (paired differences over the same 200 pairs).
  Second figure `results/final-p015/figs/final_p015_cells.png`, caption: "p = 0.15, final: pairs 100-199 + 300-399, seeds 0 + 1 (400
  episodes per cell). Per-cell 95% CIs. Comparisons are paired over the same 200 pairs and are much tighter; see the paired-difference plot."

## 2026-12-02: Spread-corrected planning (spread-kappa, job A), compared with the predictions

**What ran.** 400 episodes at p0.15, seed-0 weights, pairs 100-199, S = 8; 16:23-17:38, `done; failed phases: none`. `VERIFY: PASS`. Every paired
number was recomputed by separate code: PASS. Plan and read-outs: fac1fc3 + Amendment 1. kappa: mix 1.15, flow 1.3.

**Limits.** (1) kappa was fitted and measured on the same 62 H3 items (pairs 0-97), so "ratio 1.01 / 1.06" is a bit optimistic. Coverage at those
kappas (0.635, 0.576) is still below 0.753: the spread is corrected, not fully calibrated. (2) Resolution as before: paired CI about +-0.10, so only gaps of
about 0.12 or more can show. (3) One training seed. (4) Scaling pushes rollouts away from what the models were trained on, so a drop
may come from that and not from risk aversion; this experiment cannot tell the two apart.

| head | score | success % [CI] | worst-10% cost [CI] |
|---|---|---|---|
| det | mean | 45 [35, 54] | 350.0 |
| mix | mean / mean@k1.15 | 49 [39, 59] / 52 [42, 62] | 391.3 / 367.2 |
| mix | CVaR / CVaR@k1.15 | 44 [34, 54] / 31 [22, 40] | 363.8 / 371.9 |
| flow | mean / mean@k1.3 | 39 [30, 49] / 33 [24, 43] | 405.6 / 424.8 |
| flow | CVaR / CVaR@k1.3 | 33 [24, 42] / 24 [16, 33] | 408.8 / 398.2 |

| A - B | mix: success | mix: worst-10% cost | flow: success | flow: worst-10% cost |
|---|---|---|---|---|
| CVaR@k - mean@k | -0.21 [-0.31, -0.11] | +5 [-52, +68] | -0.09 [-0.17, +0.00] | -27 [-64, +8] |
| CVaR@k - CVaR (kappa 1) | -0.13 [-0.22, -0.04] | +8 [-42, +69] | -0.09 [-0.19, +0.00] | -11 [-40, +20] |
| mean@k - mean (kappa 1) | +0.03 [-0.07, +0.13] | -24 [-60, +31] | -0.06 [-0.15, +0.02] | +19 [-4, +45] |
| CVaR@k - mean (kappa 1) | -0.18 [-0.29, -0.07] | -19 [-78, +61] | -0.15 [-0.25, -0.05] | -7 [-40, +26] |
| mean@k - det | +0.07 [-0.05, +0.19] | +17 [-45, +82] | -0.12 [-0.22, -0.02] | +75 [+18, +128] |
| CVaR@k - det | -0.14 [-0.26, -0.02] | +22 [-35, +77] | -0.21 [-0.32, -0.10] | +48 [+6, +88] |

(Minus worst-10% cost is better.) Tables: `results/spread-kappa/readout.md`; figures: `results/spread-kappa/figs/`.

**Read-outs, as written.**
- **"CVaR@k beats mean@k, or beats CVaR at kappa = 1 (mix 44%, flow 33%): the narrow spread was hiding the value of risk aversion":** no, for both heads.
  CVaR@k is 21 points below mean@k for mix (31 vs 52, CI excludes 0) and 9 below for flow (24 vs 33). It is below CVaR at kappa = 1 too: mix 31 vs 44, flow 24 vs 33.
- **"CVaR@k about equal to CVaR at kappa = 1 and not above mean@k: risk aversion doesn't pay on this task even with a calibrated spread":** partly. "Not above mean@k" holds.
  "About equal" does not for mix: it dropped 13 points, -0.13 [-0.22, -0.04]. For flow the drop of 9 is under the resolution, so it is consistent with "about equal", not confirmed.
- **So the result is outside both read-outs for mix:** widening the spread made CVaR clearly worse. It gives no support to "the narrow spread was hiding the value of risk
  aversion".
- **P1 note (mean@k also charges spread more):** mix mean@k is +0.03 [-0.07, +0.13] vs mean (no visible change); flow mean@k is -0.06 [-0.15, +0.02], and 12 points below det
  (-0.12 [-0.22, -0.02]).

**Verdict.** Spread-corrected CVaR does not help either head and hurts mix. Worst-10% cost shows no clear change from CVaR.

## 2026-12-02 (15:5x): Plan and predictions: spread-kappa and p015-more-pairs (written before either runs)

**Who decided what, and when.** Rohan states that Rohan decided this plan at 15:47, before having seen any seed-1
results. For the record, what the log shows: the seed-1 results were committed and pushed at 15:42:36 (`329a866`) and
Claude also reported them in the chat; Claude, who writes this entry and the code, had seen them. Git can show when
things were committed, not who had read what, so the 15:47 statement is Rohan's own. At the time of this entry, no kappa
sweep and neither job has run.

**Resolution, as before.** 100 pairs: paired CI about +-0.10, so only gaps of about 0.12 or more can show. Smaller gaps in
the predicted direction are "consistent with", not confirmed.

**Job A, spread-kappa (tests "the narrow spread is why CVaR doesn't help").** p0.15, seed-0 weights, pairs 100-199, S = 8.
After each rollout step the samples of a candidate are pushed away from their mean: `z_s <- zbar + kappa (z_s - zbar)`
(`zbar` = mean of the S samples for that candidate). kappa = 1 is today's planner. Cells: mix {mean, CVaR_0.25}@k and flow
{mean, CVaR_0.25}@k.
- **Choosing kappa:** H3 truth at p0.15 (S = 32, n = 4), kappa in {1, 1.5, 2, 2.5, 3}; each head gets the kappa whose spread
  ratio is closest to 1 (ties: the smaller). One number per head is fitted; the report says whether the H3 items come from
  pairs 100-199.
- **Read-outs:**
  - CVaR@k beats mean@k, or beats CVaR at kappa = 1 (mix 44%, flow 33%): the narrow spread was hiding the value of risk aversion.
  - CVaR@k about equal to CVaR at kappa = 1 and not above mean@k: risk aversion doesn't pay on this task even with a
    calibrated spread.
  - P1 note: mean is expected cost, which includes tr Sigma, so mean@k also charges spread more.

**Amendment 1 (Claude, 2026-12-02 after the first sweep, before any finer run; the plan above is unchanged).** The planned grid
{1, 1.5, 2, 2.5, 3} was run first. By the written rule, both heads get **kappa = 1** (mix: ratio 0.61 at kappa 1, 2.44 at 1.5; flow: 0.43 and
1.67), so job A would only repeat cells we already have. The grid is too coarse because the scaling compounds over the 5 rollout
steps. Change: a second, finer grid {1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.35, 1.4, 1.45}; the same rule (ratio closest to 1, ties the smaller)
is applied to both grids together. It uses the H3 items only (pairs 0-97, not the test pairs 100-199); no planning result was looked at.
Full tables: `results/h3/kappa/`. Rohan can reject this before submitting.

**Amendment 1 accepted by Rohan at ~16:20 (Rohan's time), before submitting job A:** finer kappa grid, picks mix 1.15 and flow 1.3. Job A is
submitted at peak the same evening; job B goes at 01:05 in a separate chain after A finishes.
(Timing on record: job A was submitted at 16:23; Claude committed this note at 17:28, while A was running and before any of its
results were pulled. The ~16:20 time is Rohan's statement.)

**Result of the sweep (2026-12-02 ~16:00, CPU; `results/h3/kappa/kappa_sweep.md`).** At kappa = 1 every predicted cost equals the stored H3
run. A separate recomputation of spread ratio and coverage agrees. Picks by the rule on both grids: **mix 1.15, flow 1.3**.

| head | kappa | spread ratio [CI] | coverage (0.753 = perfect) | energy score |
|---|---|---|---|---|
| mix | 1 | 0.61 [0.55, 0.68] | 0.457 | 6.85 |
| mix | **1.15** | 1.01 [0.93, 1.10] | 0.635 | 6.46 |
| flow | 1 | 0.43 [0.36, 0.51] | 0.351 | 7.94 |
| flow | **1.3** | 1.06 [0.94, 1.20] | 0.576 | 6.93 |

The spread size is right on average, but coverage is still under 0.753, so the predictions are better, not perfect. The H3 items are
pairs 0-97 (kick-check pairs), not the test pairs 100-199; one number per head was fitted on them. The same 62 items chose kappa and
measured it, so "ratio 1.01 / 1.06" is slightly optimistic.

**Job B, p015-more-pairs (lower priority, for the final report, not the talk).** Eval only, p0.15, seed-0 and seed-1 weights, on
fresh pairs (not used in training, validation, H3 or kick calibration): **pairs 300-399**. Why clean: no run log uses a pair above 199;
their 98 expert episodes share none with pairs 0-199 or with upstream's 50 eval pairs (spread study); all are excluded from training and
validation data. Pairs 200-299 were rejected, because one shares an expert episode with a pair below 200. Cells: det mean; mix {mean, mean+std, CVaR_0.25}; flow
{mean, mean+std, CVaR_0.25}.
- **Read-out:** the final p0.15 numbers pool all pairs and both seeds and are reported whatever they show. The pairs-100-199 numbers
  and the pre-registered seeds 0+1 number stay as reported.

## 2026-12-02: Seed 1 (main-s1 lite) and the pooled result, p0.15 and p0

**What ran.** `main-s1-lite`: new det, mix and flow heads trained with seed 1, then 1,400 episodes (7 cells x 2 values of p
x 100 pairs, eval seed 1). 05:03-10:15, `done; failed phases: none`. p0.05 was not run for seed 1, so it stays seed 0 only.
Epoch chosen / run: p0.15 det 1/4, mix 6/9, flow 32/35 (stopped early, not at the cap); p0 det 14/17, mix 7/10, flow 40/40.

**Checks.** Pooled summary: `VERIFY: PASS` (24 cells, 4,100 episodes). Seed 1 alone: `VERIFY: FAIL`, 1 problem: the worst-10%
interval of mix mean at p0 (67.4 vs 64.1 for the lower end). Cause: a few very large costs in that cell; 30 reruns with
4,000 resamples put that end anywhere from 63.4 to 70.5, so both values fit. The tolerance was not changed. Every paired
number below was recomputed by separate code: PASS. Kick rates overlap across cells (0.116-0.125 per step at p0.15).

"Pooled" = both seeds' episodes of a pair together; the interval resamples pairs. Each seed trained its heads once, so
the interval does not include how much results change from one training run to the next. Tables:
`results/main-s1/tables/tables.md`.

**The number promised before the results: mix mean+std - det, p0.15 (success).**

| seeds | success mix / det | difference [95% CI] | worst-10% cost difference [95% CI] |
|---|---|---|---|
| 0 | 53 / 45 | +0.08 [-0.03, +0.19] | +26 [-37, +84] |
| 1 | 43 / 43 | +0.00 [-0.10, +0.10] | +4 [-42, +43] |
| **0+1 pooled** | 48 / 44 | **+0.04 [-0.04, +0.12]** | +14 [-24, +53] |

The seed-0 lead did not come back in seed 1, and the pooled interval includes 0. We report it and do not pick a seed.

**H1 (stochastic heads vs det), success, A - B:**

| p | comparison | seed 1 | seeds 0+1 |
|---|---|---|---|
| 0.15 | mix mean - det (best mix score, after the fact) | +0.04 [-0.06, +0.14] | +0.04 [-0.03, +0.11] |
| 0.15 | flow mean - det (best flow score) | -0.02 [-0.13, +0.09] | -0.04 [-0.12, +0.04] |
| 0 | mix mean - det | -0.01 [-0.07, +0.05] | -0.01 [-0.06, +0.03] |
| 0 | flow mean - det | -0.03 [-0.10, +0.04] | -0.04 [-0.10, +0.01] |

Pooled, flow mean's worst-10% cost at p0.15 is higher than det's: +35 [+2, +66]. Change from p0 to p0.15 vs det: mix mean +0.06
[-0.03, +0.14], mix mean+std +0.09 [-0.02, +0.19], flow mean +0.01 [-0.08, +0.10].
**H1:** not supported for flow; for mix the sign is the same in both seeds (+0.04) but the interval still includes 0.

**H2 (CVaR_0.25 - mean within a head), success:** p0.15 mix -0.06 [-0.14, +0.02] (seed 1), **pooled -0.06 [-0.12, +0.01]**; flow
-0.04 [-0.14, +0.05], pooled -0.05 [-0.11, +0.01]. p0 mix -0.07 [-0.13, -0.02] (seed 1), pooled -0.06 [-0.10, -0.02]: CVaR lowers mix's
success at p0 in both seeds. **H2:** not supported.

**Exploratory, NOT pre-registered: pooled CVaR_0.25 - mean at p0.15.**

| head | success | worst-10% cost (minus is better) |
|---|---|---|
| mix | -0.06 [-0.12, +0.01] | -13 [-52, +35] |
| flow | -0.05 [-0.11, +0.01] | -1 [-14, +15] |

The seed-0 hint (mix worst-10% cost 391 -> 364 with CVaR) is weaker in seed 1 (376 -> 371) and the pooled interval covers 0. S = 32
was not run for seed 1.

**H3 on the seed-1 heads** (CPU worker, same truth files, S = 32, n = 4; `results/h3/seed1/h3_by_seed.md`; independent check PASS):

| p0.15 | spread ratio seed 0 | seed 1 | coverage seed 0 | seed 1 |
|---|---|---|---|---|
| mix | 0.61 [0.55, 0.68] | 0.63 [0.57, 0.69] | 0.457 | 0.436 |
| flow | 0.43 [0.36, 0.51] | 0.45 [0.39, 0.51] | 0.351 | 0.350 |

(0.753 coverage is perfect. det has no spread.) At p0 both heads are far too wide in both seeds (mix 10.5 and 11.2 times; flow 7.6 and
6.5 times). So "the heads predict about half the true spread" (0.43-0.63) holds for a second training run. It uses the same 62 items, so
it does not test new situations.

## 2026-12-02: Ablation, p0.15, seed 0 (ablate-p015), compared with the predictions

**What ran.** 500 episodes: 5 cells x pairs 100-199 at p = 0.15, eval seed 0, S = 8 unless "@S32". The job ran
01:05-04:29 and ended with `done; failed phases: none`. (The chain's check failed once at 03:26 and it stopped by
mistake; see the ledger.) `VERIFY: PASS` (5 cells, 500 episodes). The paired numbers were recomputed by separate
code: PASS. Predictions: the entry "Predictions for ablate-p015 and seed 1" (commit 8b9f676, plus the addendum).

**Resolution, as written before.** 100 pairs per cell. The paired interval is about +-0.10, so only gaps of about 0.12
or more can show. Smaller gaps in the predicted direction are "consistent with", not confirmed. Measured half-widths:
0.065 to 0.11.

| read-out | A | B | success A / B | change in success [95% CI] | change in worst-10% cost [95% CI] |
|---|---|---|---|---|---|
| P2 | flow mean@n1 | det mean | 35 / 45 | -0.10 [-0.21, +0.01] | +52 [-4, +104] |
| P2 | flow CVaR@n1 | flow mean@n1 | 34 / 35 | -0.01 [-0.10, +0.08] | +18 [-6, +46] |
| P2 | flow mean@n1 | flow mean (n = 4) | 35 / 39 | -0.04 [-0.12, +0.04] | -4 [-34, +32] |
| P2 | flow CVaR@n1 | flow CVaR_0.25 (n = 4) | 34 / 33 | +0.01 [-0.06, +0.08] | +12 [-19, +53] |
| P3 | flow CVaR_0.25@S32 | flow CVaR_0.25@S8 | 35 / 33 | +0.02 [-0.06, +0.10] | -3 [-32, +33] |
| P3 | flow CVaR_0.25@S32 | flow mean@S8 | 35 / 39 | -0.04 [-0.12, +0.03] | -0 [-28, +27] |
| P3 | mix CVaR_0.25@S32 | mix CVaR_0.25@S8 | 44 / 44 | +0.00 [-0.09, +0.09] | -10 [-70, +53] |
| P3 | mix CVaR_0.25@S32 | mix mean@S8 | 44 / 49 | -0.05 [-0.13, +0.03] | -38 [-87, +28] |
| P3 | flow CVaR_0.5@S8 | flow mean@S8 | 33 / 39 | -0.06 [-0.13, +0.00] | +3 [-22, +28] |
| P3 | flow CVaR_0.5@S8 | flow CVaR_0.25@S8 | 33 / 33 | +0.00 [-0.07, +0.07] | -0 [-10, +11] |

Table: `results/ablate-p015/readout_diffs.csv`. Figures: `results/ablate-p015/figs/`.

**The read-outs, one by one, as they were written.**
- **P2, "flow mean@n1 lands near det (45%)":** it got 35%, 10 points below det, -0.10 [-0.21, +0.01]. Not near det in
  the point estimate; the CI covers 0 and the gap is under the 0.12 we can see, so it is not confirmed. mean@n1 (35%) is
  the flow head's own mean prediction, and it plans 10 points worse than det: a hint that flow's gap to det is in the model,
  not in the sampling or the score. (The n = 1 samples still carry 27% of the true spread, so this is the average of 8 such samples,
  close to, not exactly, the mean. Seed 1 and the pooled data: see the entry above.)
- **P2, "flow cvar@n1 matches flow mean@n1":** 34% vs 35%, -0.01 [-0.10, +0.08]. Consistent with the prediction. Per the
  addendum, the samples do not collapse at n = 1, so the match is not evidence that they do.
- **P2, "if cvar@n1 and mean@n1 differ by a lot, report that as a finding":** they do not differ by a lot.
- **P3, "if CVaR@S32 beats CVaR@S8 (flow 33%, mix 44%) and reaches the S = 8 mean (flow 39%, mix 49%), estimator noise was
  hiding the risk signal":** no. Flow: 35% vs 33%, +0.02 [-0.06, +0.10], 4 points below the mean. Mix: 44% vs 44%,
  0.00 [-0.09, +0.09], 5 below the mean.
- **P3, "if CVaR@S32 is about the same as CVaR@S8, neither bias nor noise explains H2":** this is the case we got. By the
  rule as written, what is left is the heads' narrow spread (H3) or that risk aversion doesn't pay here. Limit: the CIs
  still allow a gain of up to +0.09 (mix) or +0.10 (flow), so "about the same" is "no gain we can see", not "proved equal".
- **P3, "flow CVaR_0.5@S8 should sit between flow mean (39%) and CVaR_0.25 (33%) if noise is the story":** it is 33%,
  equal to CVaR_0.25. The 6-point window (33 to 39) is below the resolution: untestable at n = 100.
- **Seed 1:** in; see the entry "Seed 1 (main-s1 lite) and the pooled result" above.

**Verdict.** No gain we can see from S = 32 (CIs allow up to +0.10). Nothing here supports the noise explanation of H2; all gaps are
below the resolution. Kick exposure is
comparable: realized full-kick rate 0.121-0.126 per step, CIs overlap (`results/ablate-p015/summary.csv`).

## 2026-12-01 (evening): H3 vs flow Euler steps (read-out written before the run)

Rohan asked for a sweep over the number of Euler steps on the flow head, CPU worker only, no GPU. **No
result of this sweep exists yet** when this is committed. Results go below the line.

**Setup.** `analysis/h3_check_worker.py --euler-steps 1 2 4 8 16 32` (default 4 reproduces H3), flow heads
of main-s0 at p = 0, 0.05, 0.15, plus the 20-epoch flow head (`train-p0.15-s0-es`) as a second p = 0.15
line. Same truth files, S = 32, item seeds and noise as H3 ("same" seeds; "alt" seeds show the noise of the
measurement). The noise is drawn before the Euler steps, so every n uses the same starting noise.

**Sanity check, before reading any other row.** The n = 4 row must reproduce H3's flow numbers for that
p: every raw predicted cost to 1e-5 (relative), coverage exactly, spread ratio and energy score to 1e-4.
If not, stop.

**Read-out (Rohan's rules).**
- **P2 says:** spread ratio near 0 at n = 1, rising with n.
- **Keeps climbing toward 1 by n = 16-32:** the number of steps is the main cause of H3's flow
  under-dispersion.
- **Flattens near 0.4-0.5 by n = 8:** the learned field is the cause, not the steps (the 1-D toy is at
  0.98 by n = 8).
- **p = 0, where flow is over-dispersed:** small n should move the spread toward the truth.

**What counts as which (Claude's numbers, for the cases in between):** "flat by n = 8" = the ratio
changes by less than 0.05 from n = 8 to n = 32. "Climbing toward 1" = 0.8 or more at n = 32. Anything else
is reported as "in between", with the ratio at n = 32. A spread at n = 1 that is clearly above 0 (say
> 0.1) means the learned field still depends on the starting noise at tau = 0 (a finding about P2, not a
bug).

**Caveats.** The toy is one step in 1-D with the exact field. Here it is a 5-step rollout of a learned
field, measured by the spread of the final *cost*, so only the shape (rise, then flat or not) compares.

**Results** (2026-12-01 ~20:37; `results/h3/euler/`, table `euler_steps.md`, figure `spread_vs_euler.png`).
The n = 4 check passed: every predicted cost is identical to H3 (difference 0). A second, separate
script recomputed the whole table and agreed to 1 part in a million.

Spread ratio = predicted spread / true spread (1 is perfect). Coverage: 0.753 is perfect.

| p | n | spread ratio [CI] | coverage | energy score |
|---|---|---|---|---|
| 0.05 | 1 | 0.36 [0.27, 0.46] | 0.261 | 6.26 |
| 0.05 | 2 | 0.33 [0.25, 0.43] | 0.257 | 6.25 |
| 0.05 | 4 | 0.40 [0.31, 0.51] | 0.314 | 6.11 |
| 0.05 | 8 | 0.47 [0.37, 0.60] | 0.339 | 5.96 |
| 0.05 | 16 | 0.51 [0.40, 0.64] | 0.365 | 5.86 |
| 0.05 | 32 | 0.53 [0.42, 0.66] | 0.383 | 5.81 |
| 0.15 | 1 | 0.27 [0.22, 0.34] | 0.196 | 8.40 |
| 0.15 | 2 | 0.33 [0.27, 0.40] | 0.272 | 8.26 |
| 0.15 | 4 | 0.43 [0.36, 0.51] | 0.351 | 7.94 |
| 0.15 | 8 | 0.49 [0.42, 0.56] | 0.385 | 7.74 |
| 0.15 | 16 | 0.52 [0.45, 0.59] | 0.391 | 7.62 |
| 0.15 | 32 | 0.53 [0.46, 0.61] | 0.396 | 7.55 |
| 0 | 1 | 9.75 [6.78, 14.72] | 0.339 | 4.46 |
| 0 | 2 | 7.88 [5.50, 11.78] | 0.335 | 4.71 |
| 0 | 4 | 7.61 [5.33, 11.36] | 0.397 | 4.75 |
| 0 | 8 | 8.24 [5.81, 12.29] | 0.397 | 4.66 |
| 0 | 16 | 9.19 [6.54, 13.65] | 0.399 | 4.57 |
| 0 | 32 | 9.75 [6.96, 14.44] | 0.386 | 4.52 |

(20-epoch p = 0.15 flow: 0.33 / 0.37 / 0.47 / 0.53 / 0.56 / 0.57.) Paired over the same 62 items, spread
at n = 32 minus n = 8: +0.055 [+0.042, +0.072] (p0.05), +0.046 [+0.039, +0.054] (p0.15). n = 32 minus n = 4:
+0.129 (p0.05), +0.103 (p0.15): the steps close about a fifth of the gap to 1. The energy score improves
from n = 4 to n = 32 (paired, CIs below 0) at every p.

**Verdict.**
- **n = 1 is not near zero (0.27 at p0.15, 0.36 at p0.05; 0.33 for the 20-epoch head).** P2 is about the
  optimal field, so it stands. Here, the trained field is not P2's optimal field: at n = 1 it still passes 27-36%
  of the true spread through from the starting noise. (At p0.05, n = 1 is a little above n = 2.)
- **The spread flattens, it does not climb to 1.** p0.15: 0.49 at n = 8, 0.53 at n = 32. p0.05: 0.47 -> 0.53.
  The change from n = 8 to 32 is +0.046 at p0.15 ("flat" by Claude's 0.05 line) and +0.055 at p0.05 (just over it,
  "in between"). Neither is close to 1. So the step count is not the main cause of H3's flow narrowness.
- **p = 0:** that prediction assumed the trained field matched the optimal one at tau = 0, and it does not. Small n
  does not move the spread toward the truth: the least over-spread is n = 4 (7.6x); n = 1 and n = 32 are 9.75x.
- **Training length is not the cause either** (`epochs_40_vs_20.csv`, 40-epoch minus 20-epoch flow at p0.15, paired
  over the 62 items). Spread ratio: n = 4, 0.431 vs 0.466, -0.035 [-0.107, +0.032]; n = 32, 0.534 vs 0.568, -0.034
  [-0.102, +0.028]. Energy score (higher is worse): n = 4, +0.204 [-0.124, +0.546]; n = 32, +0.233 [-0.049, +0.530].
  Doubling training did not widen the spread; validation loss kept improving (0.312 -> 0.297) while the spread
  didn't. One pair of training runs, so this rules out "more epochs help" only at this size.
- **A hint at n = 1 (added ~21:00).** The one 40-vs-20 difference that clears 0 is at n = 1: -0.053 [-0.100, -0.006]
  (alt seeds: -0.052 [-0.100, -0.006]). Longer training moved the n = 1 spread toward 0, which is the direction P2
  predicts as the trained field approaches the optimal one. It barely clears 0 and is one of six step counts, so it
  is a hint. At n >= 2 the alt seeds put the difference at -0.03 to -0.01 (same seeds: -0.03 to -0.04), all CIs
  covering 0: no change. Talk point: longer training lowers val loss (0.312 -> 0.297) and moves the tau = 0 field
  toward the theory, but doesn't widen the spread; the training loss isn't a calibration metric.
- **Scope.** The sweep measures the final cost of a 5-step rollout. It rules out the step count, but it cannot tell a
  per-step field that is too narrow from narrowness that builds up over the rollout. The truth files store only the
  end of each rollout (no per-step latents or costs), so an H = 1 check needs new simulations, which were not run.
  The safe claim is about the trained flow head, over a 5-step rollout.

## 2026-12-01 (evening): Predictions for ablate-p015 and seed 1 (written before the results)

Written and committed before tonight's chain starts (01:05 Dec 2): Rohan's predictions, recorded by
Claude. **None of the ablation or seed-1 results exist yet.** They are compared with these when they
come in, and these are not edited afterwards.

**Resolution.** n = 100 pairs per cell, and the paired CI half-width is about ±0.10 success (seed 0:
e.g. flow CVaR − mean at p0.15, −0.06 [−0.13, +0.01]; flow mean − det, −0.06 [−0.17, +0.05]). Only gaps
of about **0.12 or more** can show. A smaller gap in the predicted direction is "consistent with", not
confirmed.

Seed-0 reference cells at p0.15 (`results/main-s0/tables/tables.md`): det 45%, flow mean 39%, flow
CVaR_0.25 33%, mix mean 49%, mix CVaR_0.25 44% (S = 8, flow n_euler 4).

**1. P2, one Euler step returns the mean (flow mean@n1, cvar:0.25@n1).**
- flow mean@n1 lands near det (45%) if the learned field ignores eps at tau = 0.
- flow cvar@n1 matches flow mean@n1, because the samples collapse to one point and every score of
  them is the same.
- If cvar@n1 and mean@n1 differ by a lot, the learned field still depends on eps at tau = 0. Report
  that as a finding.
- Direct check of the collapse: the episode log does not record each plan's sample spread (`plan_costs`
  = the mean CEM score per call), so spread at n = 1 comes from H3 (see below), not from these cells.

**2. P3 / estimator noise (cvar:0.25@s32 for flow and mix, flow cvar:0.5).** Gaussian outcomes with
spread sigma, estimators as the planner computes them (mean+std with the population std). Rohan's
simulation, 400k draws; reproduced by Claude (numpy, 400k draws, seed 0) to the digits below:

| estimator | E[score] − mu | sd of the score | target |
|---|---|---|---|
| S = 8 mean | 0 | 0.35 sigma | 0 |
| S = 8 mean+std | +0.90 sigma | 0.43 sigma | |
| S = 8 CVaR_0.25 (top 2 of 8) | +1.14 sigma | 0.50 sigma | CVaR_0.25 = 1.27 sigma |
| S = 8 CVaR_0.5 (top 4 of 8) | +0.73 sigma | 0.41 sigma | CVaR_0.5 = 0.80 sigma |
| S = 32 CVaR_0.25 (top 8 of 32) | +1.24 sigma | 0.25 sigma | 1.27 sigma |

- At S = 8 the bias trims the risk penalty by ~10%. The bigger issue is noise: 1.4x the mean's sd,
  and CEM's argmin over candidates amplifies it.
- **Read-out.**
  - If CVaR@S32 beats CVaR@S8 (flow 33%, mix 44%) and reaches the S = 8 mean (flow 39%, mix 49%),
    estimator noise was hiding the risk signal.
  - If CVaR@S32 is about the same as CVaR@S8, neither bias nor noise explains H2. What's left is the
    heads' narrow spread (H3) or that risk aversion doesn't pay on this task.
  - If noise is the story, flow CVaR_0.5@S8 should sit between flow mean (39%) and flow CVaR_0.25 (33%).
  - With a ±0.10 resolution, 33 -> 39 (flow) and 44 -> 49 (mix) are about half a CI. A move of that
    size is "consistent with", not confirmed.

**3. Seed 1 (main-s1-lite, p0.15 first).** mix mean+std − det at p0.15 was +0.08 [−0.03, +0.19] on
seed 0. **We report the pooled two-seed difference whatever seed 1 shows, and don't pick a seed after
the fact.**

**Addendum, 2026-12-01 ~20:48 (the predictions above are unchanged).** After the Euler sweep (20:40, before the
ablation runs): n=1 does not collapse the samples (spread ratio 0.27 vs 0.43 at n=4, p0.15), so the n=1 cells
test less spread, not zero spread. A cvar@n1 vs mean@n1 gap is not evidence against P2.

## 2026-12-01: Main grid, seed 0 (main-s0): det / mix / flow x {mean, mean+std, CVaR_0.25} x p 0 / 0.05 / 0.15

**Question:** H1 (stochastic heads match det at p = 0 and pull ahead as p grows) and H2 (CVaR lowers
worst-10% cost and failure at a small cost in success), seed 0.

**Setup:**
- Job `jobs/submitted/main-s0.sh`, run dir `runs/main-s0`, snapshot commit `9ef6a75` (+3 uncommitted
  non-code files). Submitted 01:05 by `submit_at.sh`, NVIDIA RTX A5000, finished 08:59:19 with
  `done; failed phases: none`.
- Grid: pairs 100-199, eval seed 0 (= training seed), medium kicks, S = 8, flow n_euler 4, CRN across
  cells of a pair. 2,100 episodes = 3 p x 7 cells x 100.
- Heads, chosen epoch / epochs run (<= 40, patience 3, best val; `results/main-s0/training_summary.txt`):

  | p | det | mix | flow |
  |---|---|---|---|
  | 0 | 20 / 23 | 8 / 11 | 40 / 40 (cap) |
  | 0.05 | 4 / 7 | 8 / 11 | 40 / 40 (cap) |
  | 0.15 | 2 / 5 (train-p0.15-s0-es) | 6 / 9 (train-p0.15-s0-es) | 40 / 40 (cap) |

  Flow's val loss over its last 5 epochs (35 -> 40) fell 2.60% (p0), 0.97% (p0.05), 1.02% (p0.15):
  0.1-0.4% per epoch, a new best in 4-5 of those epochs. Still improving, slowly.
- Comparison: the seed-0 reference row (pretrained LeWM, same pairs and kicks).

**Commands:**
```
scripts/sync.sh pull "main-s0"
A=.claude/skills/report-results/scripts; P=.venv-analysis/bin/python
$P $A/aggregate.py runs/main-s0/grid runs/main-ref-pretrained-pusht/reference --seeds 0 --diff p --diff head --out results/main-s0
$P $A/verify_summary.py runs/main-s0/grid runs/main-ref-pretrained-pusht/reference results/main-s0/summary.csv --seeds 0
$P analysis/main_grid.py runs/main-s0/grid --ref runs/main-ref-pretrained-pusht/reference --seeds 0 --out results/main-s0/figs
$P analysis/check_main_grid.py --smoke runs/main-s0/grid        # CHECK_MAIN_GRID: PASS
```

**Verification:** VERIFY FAIL, 1 problem out of 24 cells (2,400 episodes):
- **The problem:** the worst-10% CI of mix CVaR at p0. aggregate gives [51.92, 237.6], the verifier
  [49.2, 239.4]: a gap of 2.7 against a tolerance of 2.6, on the lower bound.
- **Monte-Carlo noise, not a bug.** That cell's top decile hinges on 4 costs (150, 247, 280, 397).
  Twenty bootstrap reruns at the verifier's B = 4000 put the lower bound anywhere in 47.3-53.9
  (sd 1.4), and both values lie inside that range.
- Every count, success rate, worst-10% point estimate and every other CI matches. The tolerance was
  not changed. Report that CI as ~[50, 238].
- **Cross-checks:**
  - Paired differences come from `analysis/main_grid.py` (aggregate's `--diff head/cost` forms none
    here: those cells also differ in alpha, S and n_euler). Its cells equal aggregate's, and a plain
    loop reproduces every paired point estimate.
  - Kick exposure is comparable: at each p, all 7 cells' realized full-kick-rate CIs overlap
    (`results/main-s0/figs/kick_check.csv`; full rate 0.037-0.043 at p0.05, 0.121-0.126 at p0.15).

**Results (success % [95% CI], n = 100 pairs per cell; `results/main-s0/summary.csv`):**

| p | ref (pretrained) | det | mix mean | mix mean+std | mix CVaR | flow mean | flow mean+std | flow CVaR |
|---|---|---|---|---|---|---|---|---|
| 0 | 86.0 [79, 92] | **94.0** [89, 98] | 92.0 [86, 97] | 90.0 [84, 95] | 87.0 [80, 93] | 88.0 [81, 94] | 89.0 [83, 95] | 86.0 [79, 92] |
| 0.05 | 74.0 [65, 82] | **79.0** [71, 87] | 76.0 [67, 84] | 65.0 [56, 74] | 65.0 [56, 74] | 63.0 [53, 72] | 67.0 [58, 76] | 73.0 [64, 81] |
| 0.15 | 45.0 [35, 55] | 45.0 [35, 55] | 49.0 [39, 59] | **53.0** [43, 63] | 44.0 [34, 54] | 39.0 [30, 49] | 37.0 [28, 47] | 33.0 [24, 42] |

Worst-10% final cost (lower is better): p0.15 det 350.0 [298.4, 401.6], mix mean 391.3, mix CVaR 363.8,
flow mean 405.6, flow CVaR 408.8, ref 422.8 [362.9, 464.1]. All cells: `results/main-s0/summary.md`.
Plan time per call: det 1.04 s, mix 6.10 s, flow 6.63-6.65 s.

**Paired differences (A − B over the 100 pairs, 95% pair-bootstrap CI; `results/main-s0/figs/diffs.csv`):**

| p | mix mean − det | flow mean − det | mix CVaR − mix mean: success ; worst-10% | flow CVaR − flow mean: success ; worst-10% |
|---|---|---|---|---|
| 0 | −0.02 [−0.08, +0.04] | −0.06 [−0.12, −0.01] | −0.05 [−0.12, +0.01] ; +50.0 [+0.2, +115.7] | −0.02 [−0.09, +0.05] ; −6.7 [−74.5, +63.3] |
| 0.05 | −0.03 [−0.12, +0.06] | −0.16 [−0.25, −0.07] | −0.11 [−0.20, −0.02] ; −16.5 [−63.4, +36.6] | +0.10 [+0.01, +0.19] ; −60.3 [−123.2, +6.0] |
| 0.15 | +0.04 [−0.05, +0.13] | −0.06 [−0.17, +0.05] | −0.05 [−0.14, +0.03] ; −27.5 [−108.3, +55.7] | −0.06 [−0.13, +0.01] ; +3.1 [−22.6, +28.9] |

Does a head pull ahead as p grows? The difference-in-differences of success, paired over pairs:

  DiD_g = (s_head,g(0.15) − s_det,g(0.15)) − (s_head,g(0) − s_det,g(0))

Mean over the 100 pairs, CI by bootstrap over pairs (`results/main-s0/did.txt`):
- mix mean +0.06 [−0.05, +0.17]; mix mean+std +0.12 [−0.01, +0.25];
- flow mean +0.00 [−0.11, +0.12]; flow CVaR −0.04 [−0.17, +0.10].

Fine-tuned det − pretrained ref: success +0.08 [+0.01, +0.15] at p0, +0.00 [−0.10, +0.10] at p0.15;
worst-10% −72.9 [−131.9, −8.9] at p0.15.

**Verdict** (rules: decision 2026-12-01; support needs a 95% CI excluding 0):
- **H1: not supported for flow, inconclusive for mix.**
  - flow is worse than det at p0 (−0.06 [−0.12, −0.01]) and p0.05 (−0.16 [−0.25, −0.07]), and not
    ahead at p0.15.
  - mix matches det at p0 (CI within ±0.10). It is +0.04 at p0.15 (mean+std +0.08) with CIs including
    0, and its DiD is positive but includes 0.
- **H2: not supported.**
  - In none of the 6 head x p comparisons does CVaR lower the worst-10% cost with a CI excluding 0.
  - At p0 it raises it for mix (+50.0 [+0.2, +115.7]).
  - It costs mix 5-11 points of success.
  - The one favorable cell is flow at p0.05 (success +0.10 [+0.01, +0.19], worst-10% −60 [−123, +6]).
    With 12 tests at the 95% level, one such result is about what chance alone gives, so it is not
    evidence.
- **What would change this:** seed 1 (main-s1-lite, tonight) showing the same p0.15 mix advantage, and
  the ablation's CVaR alpha sweep. The flow head being both worse calibrated (H3) and worse at planning
  points at the flow head itself (too narrow; see the Euler sweep entry for what does not explain it)
  rather than at CVaR as a cost.

## 2026-12-01: H3 calibration of the p = 0.15 heads (seed 0), independently checked

**Question (H3):** does the planner's predicted spread track the simulator's realized spread?

**Setup:**
- Truth: `runs/h3-truth-100p` (cvar/calibration/truth.py, worker, 2026-11-30). 62 (state, 25-action plan)
  items from the kick-check p0 episodes of pairs 0-99 (not grid pairs), 32 kicked rollouts each,
  medium kicks. Fired rate 0.1501 per step at p = 0.15; 98.2% of rollouts had a kick.
- Predictions: `RiskCostModel.predict_final` (the planner's own rollout, n_euler 4), noise seeded per
  item. Scorer: `cvar/calibration/score.py` (loop on the worker, `runs/h3-score`).
- Heads: det/mix/flow of `runs/train-p0.15-s0-es` (chosen epochs 2/5, 6/9, 20/20) and main-s0's flow
  p0.15 (40/40, at the cap).
- Independent check: `analysis/h3_check_worker.py` (worker; separate ES code, truth recomputed, samples
  drawn twice) + `analysis/h3_check.py` (laptop; per-item comparison, own ranks/bootstrap, paired
  comparisons, perfect-model references).

**Commands:**
```
scripts/sync.sh pull "h3-score"; scripts/sync.sh pull "h3-check"
.venv-analysis/bin/python analysis/h3_check.py --out results/h3/check      # H3_CHECK: PASS
```

**Verification:** every per-item value (ES, truth-split ES, coverage, sd_pred, sd_true) equals
score.py's CSV to <= 1.3e-5; summaries equal; bootstrap CIs agree. c_true = ||y - z_goal||^2 to 4e-5.
Redacted copies: `results/h3/score/`, check output `results/h3/check/`.

**Results (p = 0.15, S = 32; CI = bootstrap over the 62 items):**

| head | ES [CI] | 80% coverage [CI] | Spearman(sd_pred, sd_true) [CI] | spread ratio |
|---|---|---|---|---|
| det (S = 1) | 9.40 [8.55, 10.26] | 0 | n/a | 0 |
| mix | 6.85 [6.18, 7.55] | 0.457 [0.405, 0.512] | 0.806 [0.686, 0.883] | 0.614 |
| flow, 20 epochs | 7.73 [6.93, 8.59] | 0.357 [0.310, 0.405] | 0.623 [0.452, 0.759] | 0.466 |
| flow, 40 epochs (main-s0) | 7.94 [7.09, 8.87] | 0.351 [0.297, 0.402] | 0.549 [0.366, 0.697] | 0.431 |
| perfect model (reference) | 5.24 (truth split) | 0.753 | | 1 |

Paired over items (A − B): mix − flow20: ES −0.88 [−1.27, −0.50], coverage +0.10 [+0.03, +0.17],
Spearman +0.18 [+0.05, +0.32]. flow40 − flow20: ES +0.20 [−0.13, +0.54], Spearman −0.07 [−0.22, +0.08].

**Reading notes (from the check; decision 2026-12-01):**
- A perfectly calibrated model reaches 0.753 coverage, not 0.80, with S = 32 and the [q_0.1, q_0.9]
  rule (0.622 at S = 8). Confirmed on the truth itself: 16 true costs cover the other 16 at 0.718
  (0.707 expected).
- The spec's ES (V-statistic) rises at small S: compare ES only at equal S. The unbiased versions are
  in `results/h3/check/h3_check.csv` (floor 4.92).
- Redrawing the model noise moves Spearman by up to 0.06 (mix 0.806 -> 0.746); the item bootstrap
  does not include that.

**Verdict:** partly supported at p = 0.15. Both stochastic heads rank items by true spread (Spearman
0.81 and 0.62, CIs well above 0) but are under-dispersed (spread ratio 0.47-0.61; coverage 0.36-0.46 vs
0.75). mix is better calibrated than flow on all three metrics (paired). Training flow to 40 epochs
did not help.

**Update 2026-12-01 16:40: the p = 0 and 0.05 heads (main-s0) scored by the overnight loop; the
independent check covers all 10 heads (H3_CHECK PASS).** S = 32 (det S = 1):

| p | head (chosen epoch) | ES [CI] (floor) | coverage [CI] (perfect 0.753) | Spearman [CI] | spread ratio |
|---|---|---|---|---|---|
| 0.05 | det (4/7) | 7.13 [6.28, 8.00] (3.42) | 0 | n/a | 0 |
| 0.05 | mix (8/11) | 5.54 [4.83, 6.32] | 0.493 [0.422, 0.565] | 0.805 [0.697, 0.874] | 0.692 |
| 0.05 | flow (40/40) | 6.11 [5.35, 6.89] | 0.314 [0.251, 0.380] | 0.466 [0.238, 0.646] | 0.401 |
| 0 | det (20/23) | 5.54 [4.43, 6.74] (0.09) | 0 | n/a | 0 |
| 0 | mix (8/11) | 4.63 [3.67, 5.71] | 0.420 [0.304, 0.545] | 0.385 [0.117, 0.612] | 10.50 |
| 0 | flow (40/40) | 4.75 [3.78, 5.81] | 0.397 [0.282, 0.519] | 0.267 [−0.002, 0.510] | 7.61 |

At p0.05, paired over items, mix − flow: ES −0.57 [−0.90, −0.26], coverage +0.18 [+0.08, +0.27],
Spearman +0.34 [+0.15, +0.55]. At p0 the true within-item spread is ~1.4, and both heads over-predict it 8-10x. Correction
(2026-12-01 evening): that 1.4 is not friction/mass. The truth, training data and grid all run with
randomize_physics off (checked in the worker: applied flag 0, damping 0, block mass 1.0 in every rollout).
It is pymunk contact state that depends on the per-rollout reset seed (PushT.reset places a random goal
pose and rebuilds the space before the state is set): with one seed for all rollouts the spread is exactly
0; with per-rollout seeds 11.3% of rollouts (224 of 1984) leave the item's median outcome, in 59 of 62
items, and 5 items carry 45% of the summed std (median item std 0.63, ~1.8% of the item's cost). Eval
episodes and training episodes are reset with per-episode seeds too, so this is the same simulator noise
the heads were trained and evaluated under; the truth is not regenerated. Diagnostic:
`runs/h3-check/p0_diag.json` (8 items x 8 rollouts, varied vs fixed seed).

**Verdict (all p):** partly supported. Where there is real noise, the spread ranks items correctly
(mix 0.81 at both p > 0) but is too narrow (ratio 0.40-0.69). The heads are over-dispersed at p0. mix is
better calibrated than flow wherever there is noise.

## 2026-11-30: Reference row, pretrained LeWM on the main-grid protocol (seeds 0 and 1, complete)

**Question:** the baseline every main-grid cell is compared with. How does pretrained LeWM (det, S = 1,
upstream CEM) do on pairs 100-199 at p = 0 / 0.05 / 0.15 with medium kicks?

**Setup:**
- Job `jobs/submitted/ref-pretrained-pusht.sh`. Run dir `runs/main-ref-pretrained-pusht/reference`.
  Protocol: decision 2026-11-14; CRN across conditions within a seed. Both pods on an NVIDIA RTX A5000.
- First submission 2026-11-30 18:14 (code `e7bab36`, peak): stalled at 426/600 episodes when the
  cluster's `~/private` hit its disk quota (~18:26). Seed 0 was complete, seed 1 at 42 pairs.
- Resubmitted 21:35 through `scripts/submit_at.sh now` (code `b0ecd93`, peak; also the live test of
  the chain mechanics): resumed, the remaining 174 episodes, `done; failed phases: none` at 21:41.
- 600 episodes = 100 pairs x 3 conditions x 2 eval seeds, no duplicate (condition, seed, pair) keys.

**Commands:**
```
scripts/sync.sh pull "main-ref-pretrained-pusht"
A=.claude/skills/report-results/scripts; P=.venv-analysis/bin/python; R=runs/main-ref-pretrained-pusht/reference
$P $A/aggregate.py "$R" --seeds 0,1 --diff p --out results/ref-pretrained-pusht/pooled
$P $A/aggregate.py "$R" --seeds 0 --diff p --out results/ref-pretrained-pusht/seed0
$P $A/aggregate.py "$R" --seeds 1 --diff p --out results/ref-pretrained-pusht/seed1
$P $A/aggregate.py "$R" --seeds 0,1 --by-seed --out results/ref-pretrained-pusht/by-seed
$P $A/verify_summary.py "$R" results/ref-pretrained-pusht/<dir>/summary.csv     # each dir
```

**Verification:** VERIFY PASS for pooled (3 cells, 600 episodes, 3 paired differences), seed 0
(3 cells, 300), seed 1 (3 cells, 300, 3 paired differences) and by-seed (6 cells, 600); pair-bootstrap
CIs reproduced.

**Results, pooled over eval seeds 0 and 1 (100 pairs, 200 episodes per cell; CI = pair bootstrap):**

| p | success % [95% CI] | worst-10% final cost [95% CI] | kicks/step fired ; full [95% CI] | plan calls / episode |
|---|---|---|---|---|
| 0 | 86.0 [79.5, 92.0] | 123.5 [67.84, 205.2] | 0 ; 0 | 1.28 |
| 0.05 | 74.0 [67.0, 81.0] | 262.5 [193.6, 323.8] | 0.0483 ; 0.0371 [0.0318, 0.0425] | 1.40 |
| 0.15 | 47.0 [39.5, 54.5] | 403.3 [352.1, 441.4] | 0.1482 ; 0.1203 [0.1112, 0.1291] | 1.64 |

Paired over the 100 pairs (A - B; each pair's two seeds averaged first):
- p0 - p0.05: success +0.120 [+0.065, +0.175], worst-10% cost -139 [-207.1, -64.63].
- p0 - p0.15: success +0.390 [+0.305, +0.475], worst-10% cost -279.8 [-340.8, -201.1].
- p0.05 - p0.15: success +0.270 [+0.195, +0.350], worst-10% cost -140.8 [-187.6, -92.44].

**Per seed (100 episodes per cell):**

| p | seed 0 success % [CI] | seed 1 success % [CI] | seed 0 worst-10% | seed 1 worst-10% |
|---|---|---|---|---|
| 0 | 86.0 [79.0, 92.0] | 86.0 [79.0, 92.0] | 131.2 [63.65, 229] | 115.7 [68.34, 180.3] |
| 0.05 | 74.0 [65.0, 82.0] | 74.0 [65.0, 82.0] | 251.2 [168.7, 328.6] | 273.8 [176.4, 357.5] |
| 0.15 | 45.0 [35.0, 55.0] | 49.0 [39.0, 59.0] | 422.8 [362.9, 464.1] | 379 [307.2, 423.3] |

Seed 1 paired drop p0 - p0.15: +0.370 [+0.270, +0.480] (seed 0: +0.410 [+0.300, +0.520]).

**Verdict:**
- The two seeds agree: identical success at p0 and p0.05, 45 vs 49% at p0.15. Pooling narrows the
  p0 -> p0.15 drop to +0.39 [+0.31, +0.48]. It also matches the pairs 50-99 kick-check replication
  (+0.42 [+0.26, +0.58]).
- This is the reference row for the main grid. The heads trained by main-s0 are compared with it on
  the same pairs and the same eval seed 0 (seed-0 row above). The main-grid seed-1 runs compare with
  the seed-1 row.
- Fired kick rates match p (0.0483 and 0.1482 per step pooled). Plan calls per episode rise with p
  (1.28 -> 1.64) and match the su_plan assumptions.

## 2026-11-30: First head training at p = 0.15, seed 0 (det, mix, flow; early-stopping recipe)

**Question:** training cost on the GPU, how many epochs each head needs, and the planning-shaped
rollout cost per CEM iteration (for the main-grid SU plan). Not an H1-H3 test.

**Setup:**
- Job `jobs/submitted/train-heads-p015-s0.sh`, run dir `runs/train-p0.15-s0-es`, code `1dcbc17`.
  Submitted 2026-11-30 15:28, finished 16:04 with no failed phases, on an NVIDIA RTX A5000.
- Data: `main-grid-v1/cond-p0.15` (438,462 windows: 416,763 train, 21,699 val, of which the first
  20,000 are used). LeWM windows, upstream optimizer (AdamW 5e-5, wd 1e-3, batch 128, clip 1, bf16).
- Recipe (decision 2026-11-30): at most 20 epochs, val every epoch with fixed draws, early stop with
  patience 3, best-val weights.
- Before this: a 100-epoch submission (14:13) was stopped by Rohan after ~3 det epochs (17.1 ms/step,
  val flat), and three launches got stuck in Init (ledger).

**Commands:** `scripts/sync.sh pull "train-p0.15-s0-es"`. The numbers below are read from
`runs/train-p0.15-s0-es/<head>-p0.15-s0/{done.json,metrics.jsonl}`. They are training logs, not
per-episode results, so the report-results verifier doesn't apply.

**Results (A5000):**

| head | chosen epoch | epochs run | val loss: step 0 -> chosen | one-step MSE (sum, last pos.): step 0 -> chosen | median step | wall (training) | rollout N = 300 x S, 5 steps |
|---|---|---|---|---|---|---|---|
| det | 2 | 5 (patience) | 0.07868 -> 0.06890 | 14.99 -> 13.15 | 15.7 ms | 252 s | 0.0196 s (S = 1) |
| mix | 6 | 9 (patience) | 2.1611 -> 1.7240 | 15.17 -> 13.48 | 16.1 ms | 479 s | 0.1012 s (S = 8) |
| flow | 20 (= the cap) | 20 | 1.9565 -> 0.3124 | 207.7 -> 16.58 | 20.0 ms | 1,321 s | 0.1095 s (S = 8, 4 Euler steps) |

- **det:** train loss kept falling (0.0935 -> 0.0623) while val turned up after epoch 2.
  Fine-tuning the pretrained trunk on p0.15 data overfits within a few epochs.
- **flow never stopped improving:** val 0.684 (epoch 1) -> 0.355 (8) -> 0.323 (15) -> 0.312 (20), still
  about 1% per epoch at the cap.
- **flow's mean-of-8 one-step MSE rose 15.21 -> 16.58** from epoch 8 to 20 while the flow-matching loss
  fell. With 8 samples, E||mean_8 - z||^2 = ||E X - z||^2 + tr(Sigma)/8, so a model that learns more
  spread scores worse on this column even when its distribution improves. **That column is never used
  for selection**; each head is selected on its own loss.
- **Timing:** ~51-66 s per epoch (3,255 steps plus validation). A planning-shaped rollout at S = 8 costs
  about 5x the deterministic one. The flow head's velocity network adds only 8% over the mixture's at
  S = 8 (f = 0.022 of a trunk pass, not the 0.1 assumed).
- On the A5000, get_cost at S = 8 is ~0.117 s vs 0.214 s from the A30 fit (`results/phase0/su_plan.md`).

**Verdict:**
- det and mix at p0.15 are final, chosen by patience well inside the cap, so the later 40-epoch cap
  would give the same result.
- flow p0.15 is re-trained under the 40-epoch cap (decision 2026-11-30 evening), in `main-s0`.
- The timings re-size the Dec 3 plan (`su_plan.md`).

## 2026-11-29: Eviction test + pairs 50-99 replication; main-grid data collection

**Question / hypothesis:** infrastructure, not H1-H3: (a) does a real pod deletion stop a job cleanly
and does the resubmission resume it without duplicates; (b) does the kick-size rule pick medium on
pairs 50-99 as it did on 0-49 (replication, never pooled); (c) does collection produce the planned,
paired training data.

**Setup:** (a, b) `jobs/submitted/evict-test-eval-pusht.sh`, code at `41fa3a8` (re-smoked on CPU at
HEAD first: exit 0, drift exact, 57/57 pytest); pretrained LeWM, kick check on our seed-0 pairs
50-99 x 5 conditions, upstream CEM; Rohan deleted the pod at 94 episodes, then resubmitted.
(c) `jobs/submitted/collect-main-grid.sh` (code `90ce498`, header-only changes since): 3 conditions
x 4,000 paired episodes. First launch stuck in Init on a node whose course-workspace NFS mount failed
("No route to host"), deleted after ~30 min; the resubmission ran normally.

**Commands:**
```
scripts/sync.sh pull "phase0-evict-test"
.venv-analysis/bin/python cvar/eval/kick_check_report.py runs/phase0-evict-test/kickcheck --out results/phase0/evict-replication
.venv-analysis/bin/python .claude/skills/report-results/scripts/aggregate.py runs/phase0-evict-test/kickcheck --out results/phase0/evict-replication/agg --diff p --diff kick
.venv-analysis/bin/python .claude/skills/report-results/scripts/verify_summary.py runs/phase0-evict-test/kickcheck results/phase0/evict-replication/agg/summary.csv
```

**Results:**
- (a) Kill: SIGTERM forwarded by the job script (PID 1's child), python stopped between episodes 0.4 s
  after SIGTERM, phase exit 75 at 1.8 s (grace period 30 s). Resume: "156 episodes to run (94 already
  logged)", 250 total, no duplicates (aggregator and verifier), no failed phases. **PASS.**
- (b) Pairs 50-99, pretrained LeWM (pair-bootstrap CIs, verifier PASS):

  | condition | success | paired drop vs p0 [95% CI over pairs] |
  |---|---|---|
  | p0 | 0.84 | - |
  | p0.15 medium | 0.42 | +0.42 [+0.26, +0.58] |
  | p0.15 large | 0.26 | +0.58 [+0.44, +0.72] |

  Rule: medium qualifies (drop >= 0.10, CI excludes 0, success >= 0.30); large fails the floor.
  **Same choice as pairs 0-49 (medium).** CRN exact on all 50 pairs. Realized kicks at p0.15 medium:
  0.154 fired / 0.122 full-size per step.
- (c) Per condition: 4,000 episodes (1,500 replay / 1,500 noisy replay / 1,000 weak), 494,462 steps
  (= plan), 40 chunks; fired kicks per step 0.0 / 0.0499 / 0.1497 at p = 0 / 0.05 / 0.15 (full-size
  0.0 / 0.035 / 0.107); fp16 rounding / step-change MSE <= 4e-6; episodes paired across p (same
  index, source, reset seed, kind); 1.2 GB on `~/private`; ~1,240 env steps/s.

**Verdict:** eviction path works end to end; medium replicates; training data ready.

**Caveats:** one deletion at one point in an episode; the replication has 50 pairs (CI half-width
~0.16). Actual SU for both jobs: pending (Dashboard).

## 2026-11-13: GPU smoke job (smoke-eval-pusht): timings, upstream eval, closed-loop kick check

**Question / hypothesis:** infrastructure, not H1-H3: (a) what planning and encoding cost on the GPU;
(b) does the pretrained LeWM reproduce on PushT through our eval path; (c) which kick size the
confirmed rule picks (decisions.md: "Kick size = medium").

**Setup:** pretrained LeWM, upstream eval config (CEM 300 x 30, top 30, horizon 5, replan every 25
env steps, 50-step budget). Upstream eval: upstream's seed-42 pairs 0-9, p = 0, dataset frames.
Kick check: our seed-0 pairs 0-49 x {p0, p0.05/p0.15 x medium/large}, rendered frames, kick + CEM
seeds identical per pair across conditions. Code at `35caf5b`. Job `jobs/submitted/smoke-eval-pusht.sh`.
GPU: NVIDIA A30 (driver 580.126.20, CUDA 12.8), 4 CPUs. Script runtime 12.8 min (18:46:34 to
18:59:24, peak); actual SU from the Dashboard: pending (Rohan).

**Commands:**
```
scripts/sync.sh pull "phase0-gpu-eval-pusht"
.venv-analysis/bin/python cvar/eval/kick_check_report.py runs/phase0-gpu-eval-pusht/kickcheck --out results/phase0/kickcheck
.venv-analysis/bin/python .claude/skills/report-results/scripts/aggregate.py "runs/phase0-gpu-eval-pusht/kickcheck" --out results/phase0/gpu-kickcheck
.venv-analysis/bin/python .claude/skills/report-results/scripts/verify_summary.py "runs/phase0-gpu-eval-pusht/kickcheck" results/phase0/gpu-kickcheck/summary.csv
(same two for upstream -> results/phase0/gpu-upstream)
```

**Results** (verifier: PASS for both phases; kick-check stats also recomputed independently):

| cell | n | success [95% Wilson] | paired drop vs p0 [95% CI] | kicks/step fired ; full | plan time (s) |
|---|---|---|---|---|---|
| upstream pairs, p0 | 10 | 1.00 [0.72, 1.00] | - | - | 1.21 |
| ours, p0 | 50 | 0.88 [0.76, 0.94] | - | 0 ; 0 | 1.21 |
| ours, p0.05 medium | 50 | 0.76 [0.63, 0.86] | +0.12 [+0.02, +0.22] | 0.054 ; 0.038 | |
| ours, p0.15 medium | 50 | 0.56 [0.42, 0.69] | +0.32 [+0.18, +0.48] | 0.158 ; 0.122 | |
| ours, p0.05 large | 50 | 0.60 [0.46, 0.72] | +0.28 [+0.14, +0.42] | 0.050 ; 0.035 | |
| ours, p0.15 large | 50 | 0.28 [0.18, 0.42] | +0.60 [+0.46, +0.74] | 0.156 ; 0.116 | |

Timings (`results/phase0/gpu_timing.json`): get_cost median 0.041 / 0.116 / 0.213 / 0.413 s at
N = 300 / 1200 / 2400 / 4800 (fit 0.0161 + 0.0248 N/300 s; peak memory 0.10-0.46 GB); plan call 1.21 s
median (371 calls); encoder 1,883 frames/s (batch 256); collect+encode in one process 328 steps/s
(env + render 406 steps/s, encode 1,738 frames/s in the loop; on-device preprocessing identical to
eval.py's, max |emb diff| 0.0); 4 collector processes 1,345 steps/s; fp16 rounding MSE / consecutive-
step MSE = 1.4e-6 over 4,000 steps (max round error 0.0019, max |z| 4.24). Venv cold build 185 s.
Planner CRN on GPU: first-plan actions identical across all 5 conditions for all 50 pairs; repeat
identical.

**Verdict:** (a) planning is 20x faster than the 4-CPU worker (1.21 vs 23.9 s per plan call);
(b) upstream pairs 10/10; (c) the rule picks **medium**, the smallest kick size that qualifies
(confirmed by Rohan), pending the 50-99 replication.

**Caveats:** n = 10 upstream episodes; rendered frames on our pairs (p0 0.88 vs 1.00 on upstream
pairs is a different pair set, not a like-for-like comparison); one GPU model.

**Next:** eviction test (also the 50-99 replication); then collect + encode the 3 main-grid
conditions with medium kicks (GPU vs CPU: Rohan picks).

## 2026-11-13: Phase 0 (week A): infrastructure, pretrained LeWM on CPU, stochastic PushT spread

**Question / hypothesis:** none of H1-H3 yet. Phase 0 checks that the pieces work and sets the
stochastic-PushT magnitudes: does the pretrained checkpoint load and plan on CPU, does p = 0
reproduce upstream PushT exactly, how far does a fixed plan's outcome spread under kicks, and what
do data and planning cost.

**Setup:** CPU worker pod (4 CPUs), ephemeral venv from `requirements.lock.txt`. Pretrained
`quentinll/lewm-pusht`. Spread study: upstream's 50 eval pairs x 32 kick seeds, expert's 25 actions
open loop, kicks small / medium / large x p in {0, 0.05, 0.15} (+ medium with physics on).
Code at commits up to `35caf5b`. GPU smoke job `jobs/submitted/smoke-eval-pusht.sh` submitted
2026-11-13 18:46 (peak), est 1.0 h; results pending.

**Commands:**
```
scripts/remote.sh "scripts/withvenv.sh python -m pytest -q tests/"                       # 51 passed
scripts/remote.sh "scripts/withvenv.sh python -m cvar.planning.bench_cpu --out runs/phase0-cpu-bench"
scripts/remote.sh "bash scripts/snapshot_run.sh spread python -m cvar.envs.spread_study --out runs/phase0-spread --n-plans 50 --seeds 32"
.venv-analysis/bin/python cvar/envs/plot_spread.py runs/phase0-spread --out results/phase0/spread
scripts/remote.sh "scripts/withvenv.sh python -m cvar.data.render_check --out runs/phase0-render-check"
```

**Results** (all from files in `results/phase0/`):

| what | number | file |
|---|---|---|
| params (encoder / predictor / action enc / projector / pred_proj / total) | 5,501,376 / 10,791,360 / 156,206 / 792,768 / 792,768 / 18,034,478 | `pretrained_cpu.json` |
| default plan call (300 x 30 CEM), CPU, 4 threads | 23.9 s median of 3 (0.80 s per get_cost) | `pretrained_cpu.json` |
| env steps/s, CPU: no render / 224 px render | 3,373 / 416 | `data_probe.json` |
| frozen encoder on CPU, batch 64 | 41.7 frames/s | `data_probe.json` |
| eval states + scalers re-derived from the real h5 by independent code | 20/20 checks pass | `expert_eval_states_verify.json` |
| expert columns kept (no pixels) + 50 eval episodes' frames | 172 MB, 17/17 checks pass | `expert_columns_summary.json` |
| render vs dataset frame, latent squared distance (median) | 0.38 (one env step: 1.37; start-goal: 332) | `render_check.json` |

Spread study, open-loop success [95% CI over pairs] (verifier: separate recomputation, 0 mismatches):

| kicks | p = 0 | p = 0.05 | p = 0.15 |
|---|---|---|---|
| small (2-10 px, +-5 deg) | 1.000 | 0.974 [0.961, 0.986] | 0.904 [0.878, 0.930] |
| medium (5-20 px, +-10 deg) | 1.000 | 0.854 [0.825, 0.884] | 0.604 [0.559, 0.644] |
| large (10-40 px, +-20 deg) | 1.000 | 0.621 [0.587, 0.656] | 0.289 [0.253, 0.325] |

Realized kicks per step at p = 0.05 / 0.15: fired 0.049 / 0.149, full-size 0.035 / 0.107 (medium).

Figures: `results/phase0/spread/spread_scatter.png`, `results/phase0/spread/spread_ecdf.png`

**Verdict:** infrastructure works on CPU; medium kicks give a graded open-loop effect (1.00 / 0.85 /
0.60) and are the provisional choice. The final kick size waits for the closed-loop check in the GPU
smoke job, decided by the confirmed rule (decisions.md, "Kick ranges").

**Caveats:** open loop only; one CPU type; GPU timings not measured yet (the SU estimates assume
2 s per plan call). Rendered start/goal frames stand in for dataset frames on our seed-0 pairs.

**Open items (before week B work starts):**
1. GPU smoke job results -> kick size by the rule; SU estimate for the spec section-7 grid from the
   get_cost timings; GPU vs CPU collect+encode for the 3 main-grid conditions (Rohan picks).
2. `~/private` quota (Rohan) -> whether the two `randomize_physics` conditions get data.
3. **Eviction test, before the first multi-hour GPU job:** `jobs/queue/evict-test-eval-pusht.sh`
   (queue this weekend; the week's SU expire Monday 00:00 Pacific). Kick check on our pairs 50-99 (extra
   paired data), own RUN_ID. Once >= 10 episodes are logged, Rohan deletes the pod; pass criteria and
   the resubmit step are in the job header. `kubectl delete pod` gives the default grace period
   (30 s unless the pod spec sets more), so the phase must stop within it; one GPU episode
   (<= 2 plan calls) should fit, and the test checks it. Every GPU job now writes PID 1's command
   line and its own pid / ppid / pgid / sid to env.txt (gpu-job template).
4. ~~Commit the job move / ledger line~~ done (`c0b0463`); from now on after every submission.

**Next:** week B: collect + encode the 3 main-grid conditions (chunked, resumable,
`snapshot_run.sh`), then train the deterministic, mixture and flow heads.

