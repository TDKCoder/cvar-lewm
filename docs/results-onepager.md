# CVaR-LeWM: results on one page (for the Dec 3 slides)

Status: **template, filled in as results arrive.** Every number here is copied from a verified file
(path given per block); `TBD` = not run yet. Pair = eval (start, goal) pair; all CIs are 95% percentile
bootstrap over pairs (all episodes of a pair resampled together; spec section 5). Grid: pairs 100-199,
S = 8, flow n_euler = 4, medium kicks, eval seed = training seed.

Verdict rules (written before the grid results, Claude's proposal 2026-12-01, for Rohan's review):
"supported" needs the stated sign with a 95% CI that excludes 0; "not supported" = CI excludes 0 with
the opposite sign; otherwise "inconclusive (CI includes 0)". "Match" at p = 0 = the CI of the difference
lies within ±0.10 success.

## Baseline: pretrained LeWM (reference row)

Source: `results/ref-pretrained-pusht/` (EXPERIMENTS 2026-11-30, VERIFY PASS). Seed 0 is the row the
seed-0 grid is compared with.

| p | success, seed 0 | success, seeds 0+1 | worst-10% cost, seeds 0+1 |
|---|---|---|---|
| 0 | 86.0 [79.0, 92.0] | 86.0 [79.5, 92.0] | 123.5 [67.8, 205.2] |
| 0.05 | 74.0 [65.0, 82.0] | 74.0 [67.0, 81.0] | 262.5 [193.6, 323.8] |
| 0.15 | 45.0 [35.0, 55.0] | 47.0 [39.5, 54.5] | 403.3 [352.1, 441.4] |

Kicks cost the planner 39 points of success from p = 0 to 0.15 (paired, +0.39 [+0.31, +0.48]).

## H1: stochastic heads match det at p = 0 and pull ahead as p grows

Test: paired success difference (stochastic head, mean score) − det, per p; and the paired
difference-in-differences from p = 0 to 0.15. Seed 0, 100 pairs per cell. Sources: cells
`results/main-s0/summary.csv` (VERIFY: 1 Monte-Carlo near-miss on one worst-10% CI, explained in
EXPERIMENTS 2026-12-01), differences `results/main-s0/figs/diffs.csv`, DiD `results/main-s0/did.txt`.
Figures: `results/main-s0/figs/success_vs_p.png`, `forest_success.png`.

Success % (n = 100; every head x score x p with CIs: `results/main-s0/tables/tables.md`):

| p | ref | det | mix mean | mix mean+std | flow mean |
|---|---|---|---|---|---|
| 0 | 86.0 | **94.0** [89, 98] | 92.0 [86, 97] | 90.0 [84, 95] | 88.0 [81, 94] |
| 0.05 | 74.0 | **79.0** [71, 87] | 76.0 [67, 84] | 65.0 [56, 74] | 63.0 [53, 72] |
| 0.15 | 45.0 | 45.0 [35, 55] | 49.0 [39, 59] | **53.0** [43, 63] | 39.0 [30, 49] |

| p | mix mean − det | flow mean − det | det − ref |
|---|---|---|---|
| 0 | −0.02 [−0.08, +0.04] | −0.06 [−0.12, −0.01] | +0.08 [+0.01, +0.15] |
| 0.05 | −0.03 [−0.12, +0.06] | −0.16 [−0.25, −0.07] | +0.05 [−0.05, +0.14] |
| 0.15 | +0.04 [−0.05, +0.13] | −0.06 [−0.17, +0.05] | 0.00 [−0.10, +0.10] (worst-10% −72.9 [−131.9, −8.9]) |

DiD (p0.15 vs p0, vs det): mix mean +0.06 [−0.05, +0.17], mix mean+std +0.12 [−0.01, +0.25], flow mean
+0.00 [−0.11, +0.12].

Verdict (one line): **not supported for flow** (below det at p = 0 and 0.05); **inconclusive for mix**
(matches det at p = 0; pooled over seeds 0+1 it is +0.04 at p = 0.15, CI includes 0: see "Seed 1" below).

## H2: for a fixed head, CVaR lowers worst-10% cost and failure at a small cost in mean success

Test: paired CVaR_0.25 − mean within each head, per p: worst-10% final cost (want < 0), success
(want ≥ −small; failure rate = 1 − success). Source: `results/main-s0/figs/diffs.csv`, figures
`forest_worst10.png`, `forest_success.png`.

| p | flow: Δ worst-10% | flow: Δ success | mix: Δ worst-10% | mix: Δ success |
|---|---|---|---|---|
| 0 | −6.7 [−74.5, +63.3] | −0.02 [−0.09, +0.05] | +50.0 [+0.2, +115.7] | −0.05 [−0.12, +0.01] |
| 0.05 | −60.3 [−123.2, +6.0] | +0.10 [+0.01, +0.19] | −16.5 [−63.4, +36.6] | −0.11 [−0.20, −0.02] |
| 0.15 | +3.1 [−22.6, +28.9] | −0.06 [−0.13, +0.01] | −27.5 [−108.3, +55.7] | −0.05 [−0.14, +0.03] |

Verdict (one line): **not supported**: CVaR never lowers the worst-10% cost with a CI excluding 0 and
costs mix 5-11 points of success; flow at p = 0.05 is the one favorable cell, about what chance gives
across 12 tests.

Ablation (p = 0.15, seed 0; `results/ablate-p015/`): flow n_euler = 1 (Proposition 2: few-step flow
collapses toward the mean, so CVaR should do little), flow CVaR alpha 0.5, and CVaR_0.25 at S = 32 for
flow and mix (changed 2026-12-01 from alpha 0.1: does H2 fail because S = 8 is too few samples, or
because the predicted spread is too narrow?).

| cell | success | worst-10% | Δ vs same head's mean, S = 8 (success; worst-10%) |
|---|---|---|---|
| flow mean@n1 | 35 | 402 | -0.04 [-0.12, +0.04]; -4 |
| flow cvar0.25@n1 | 34 | 420 | vs flow mean@n1: -0.01 [-0.10, +0.08] |
| flow cvar0.5 | 33 | 409 | -0.06 [-0.13, +0.00]; +3 |
| flow cvar0.25@S32 | 35 | 406 | -0.04 [-0.12, +0.03]; vs S = 8 CVaR: +0.02 [-0.06, +0.10] |
| mix cvar0.25@S32 | 44 | 353 | -0.05 [-0.13, +0.03]; vs S = 8 CVaR: +0.00 [-0.09, +0.09] |

Ablation verdict: no gain we can see from S = 32 (CIs allow up to +0.10). All gaps are below the 0.12 resolution. flow mean@n1 got 35%, not near det's 45% (-0.10 [-0.21, +0.01]).
Source: `results/ablate-p015/readout_diffs.csv` (EXPERIMENTS 2026-12-02).

## Spread-corrected planning (job A; p0.15, seed 0, 100 pairs)

kappa makes predicted outcomes spread as wide as the real ones (mix 1.15, flow 1.3; fitted and measured on the same 62 H3 items, so a bit
optimistic). Success: mix CVaR@k 31% vs mean@k 52% (-0.21 [-0.31, -0.11]) and vs CVaR at kappa 1, 44% (-0.13 [-0.22, -0.04]); flow
CVaR@k 24% vs mean@k 33% (-0.09 [-0.17, +0.00]) and vs CVaR 33% (-0.09 [-0.19, +0.00]). CVaR scored lower, not higher: no support for "the narrow
spread was holding CVaR back". Limit: scaling may also distort the rollouts, and this test cannot separate the two. Source: `results/spread-kappa/readout.md` (EXPERIMENTS 2026-12-02).

## H3: predicted spread tracks realized spread

Test: from 62 fixed (state, 25-action plan) items (kick-check pairs 0-99, not grid pairs), 32 true
simulator rollouts per item vs S predicted futures from the planner's own rollout: energy score in
latent space (lower is better; floor = truth-split ES of a perfect model), coverage of the central 80%
predicted cost interval by the true costs, Spearman(predicted cost std, true cost std) across items.
Source: `results/h3/` (copied from `runs/h3-score`, independently re-checked by `analysis/h3_check.py`).

Numbers: score.py's outputs (`results/h3/score/`), every one reproduced per item and in summary by the
independent check (`results/h3/check/`, H3_CHECK PASS 2026-12-01, all 10 heads). Grid heads: p = 0.15 det/mix from
`train-p0.15-s0-es`, the rest from main-s0.

| head (weights) | p | S | ES [CI] | 80% coverage [CI] | Spearman [CI] | spread ratio |
|---|---|---|---|---|---|---|
| det (epoch 2/5) | 0.15 | 1 | 9.40 [8.55, 10.26] | 0 (point prediction) | n/a (no spread) | 0 |
| mix (epoch 6/9) | 0.15 | 32 | **6.85** [6.18, 7.55] | **0.46** [0.40, 0.51] | **0.81** [0.69, 0.88] | 0.61 |
| flow (epoch 20/20) | 0.15 | 32 | 7.73 [6.93, 8.59] | 0.36 [0.31, 0.40] | 0.62 [0.45, 0.76] | 0.47 |
| flow (epoch 40/40, main-s0) | 0.15 | 32 | 7.94 [7.09, 8.87] | 0.35 [0.30, 0.40] | 0.55 [0.37, 0.70] | 0.43 |
| reference: perfect model | | 32 | floor 5.24 (truth-split) | **0.75** (not 0.80, see below) | | 1 |
| det (main-s0, epoch 4/7) | 0.05 | 1 | 7.13 [6.28, 8.00] | 0 | n/a | 0 |
| mix (main-s0, epoch 8/11) | 0.05 | 32 | **5.54** [4.83, 6.32] | **0.49** [0.42, 0.57] | **0.81** [0.70, 0.87] | 0.69 |
| flow (main-s0, epoch 40/40) | 0.05 | 32 | 6.11 [5.35, 6.89] | 0.31 [0.25, 0.38] | 0.47 [0.24, 0.65] | 0.40 |
| perfect model, p = 0.05 | | 32 | floor 3.42 | 0.75 | | 1 |
| det (main-s0, epoch 20/23) | 0 | 1 | 5.54 [4.43, 6.74] | 0 | n/a | 0 |
| mix (main-s0, epoch 8/11) | 0 | 32 | 4.63 [3.67, 5.71] | 0.42 [0.30, 0.55] | 0.39 [0.12, 0.61] | 10.5 |
| flow (main-s0, epoch 40/40) | 0 | 32 | 4.75 [3.78, 5.81] | 0.40 [0.28, 0.52] | 0.27 [−0.00, 0.51] | 7.6 |
| perfect model, p = 0 | | 32 | floor 0.09 | 0.75 | | 1 |

Paired over the 62 items (A − B, 95% bootstrap CI over items), S = 32:
- mix − flow (20 ep): ES −0.88 [−1.27, −0.50], coverage +0.10 [+0.03, +0.17], Spearman +0.18 [+0.05, +0.32].
- flow 40 ep − flow 20 ep: ES +0.20 [−0.13, +0.54], Spearman −0.07 [−0.22, +0.08] (more epochs: no gain).
- every stochastic head − det: ES −1.5 to −2.5, all CIs below 0.
- p = 0.05, main-s0 heads: mix − flow: ES −0.57 [−0.90, −0.26], coverage +0.18 [+0.08, +0.27],
  Spearman +0.34 [+0.15, +0.55]. p = 0: mix − flow ES −0.12 [−0.50, +0.27] (no difference).
- p = 0: the true spread is tiny (within-item cost std 1.4; physics randomization is off, this is reset-seed-dependent pymunk
  contact state: 11% of rollouts leave the item's median outcome, the rest are identical), yet the heads
  predict 7.6x (flow) and 10.5x (mix) more spread; their ES there is mostly the same bias as det's.

How to read the H3 numbers (from the independent check):
- **Coverage target at finite S.** With S = 32 predicted costs and the interval [q_0.1, q_0.9] (linear
  interpolation), a perfectly calibrated model covers 75% of true outcomes, not 80% (with S = 8: 62%;
  checked on the truth itself, 16 true costs covering the other 16: 0.72 vs 0.71 expected). Compare to 0.75.
- **Energy score depends on S.** The spec's ES (spread term over all S² pairs, diagonal included) is
  biased upward at small S: S = 8 vs 32 differences are mostly that bias (flow: V 8.09 vs 7.73, unbiased
  U 7.73 vs 7.64). Compare ES only at equal S (here 32); the unbiased floor is 4.92.
- **Sampling noise is not in the CIs.** The CIs resample items with the predicted samples fixed. Redrawing
  the model's noise moves Spearman by up to 0.06 (mix 0.81 -> 0.75; flow 0.62 -> 0.64), coverage by ~0.01.

Verdict (one line): **partly supported.** Where there is real noise (p = 0.05, 0.15) predicted spread
ranks items by true spread (mix Spearman 0.81 at both p, flow 0.47-0.62, CIs above 0), but both heads
are under-dispersed (spread ratio 0.40-0.69; coverage 0.31-0.49 vs 0.75 for a perfect model) and
over-dispersed at p = 0. mix is better calibrated than flow at p = 0.05 and 0.15 (paired, all three metrics).

Euler-step sweep (`results/h3/euler/euler_steps.csv`, flow, S = 32): p0.15 spread ratio 0.27 / 0.33 / 0.43 / 0.49 /
0.52 / 0.53 at n = 1 / 2 / 4 / 8 / 16 / 32 (p0.05: 0.36 / 0.33 / 0.40 / 0.47 / 0.51 / 0.53). It flattens near 0.5, so
more steps are not the fix for the trained flow head, over a 5-step rollout. The trained field is not P2's
optimal field: at n = 1 it still passes 27-36% of the true spread through from the starting noise. Training length:
doubling it (20 to 40 epochs) did not widen the spread (p0.15, paired: -0.035 [-0.107, +0.032] at n = 4, -0.034
[-0.102, +0.028] at n = 32); validation loss kept improving while the spread didn't
(`results/h3/euler/epochs_40_vs_20.csv`).

## Seed 1 and pooled (p0.15 and p0)

| p0.15 | seed 0 | seed 1 | seeds 0+1 pooled |
|---|---|---|---|
| mix mean+std - det, success (promised before the results) | +0.08 [-0.03, +0.19] | +0.00 [-0.10, +0.10] | **+0.04 [-0.04, +0.12]** |
| mix mean - det | +0.04 [-0.05, +0.13] | +0.04 [-0.06, +0.14] | +0.04 [-0.03, +0.11] |
| flow mean - det | -0.06 [-0.17, +0.05] | -0.02 [-0.13, +0.09] | -0.04 [-0.12, +0.04] |
| mix CVaR - mean | -0.05 [-0.14, +0.03] | -0.06 [-0.14, +0.02] | -0.06 [-0.12, +0.01] |
| flow CVaR - mean | -0.06 [-0.13, +0.01] | -0.04 [-0.14, +0.05] | -0.05 [-0.11, +0.01] |

H3 on seed 1 heads: spread ratio mix 0.63 (seed 0: 0.61), flow 0.45 (0.43); coverage mix 0.436, flow 0.350. Both seeds predict about
half the true spread. Tables: `results/main-s1/tables/tables.md`, `results/h3/seed1/h3_by_seed.md` (EXPERIMENTS 2026-12-02).

## Final p0.15 numbers (200 pairs x 2 seeds; plan: reported whatever they show)

Pairs 100-199 and 300-399, seeds 0 and 1, 400 episodes per cell (`results/final-p015/tables.md`, EXPERIMENTS 2026-12-05). Success: det 44.2,
mix mean 47.0, mix mean+std 44.8, mix CVaR 41.5, flow mean 41.0, flow CVaR 35.5.

| A - B | change in success [CI] | change in worst-10% cost [CI] |
|---|---|---|
| mix mean+std - det (pre-registered) | +0.005 [-0.048, +0.060] | +4.6 [-16.5, +25.2] |
| mix mean - det | +0.028 [-0.020, +0.075] | +8.3 [-17.1, +31.5] |
| flow mean - det | -0.033 [-0.087, +0.022] | +21.7 [+3.6, +38.7] |
| mix CVaR - mean | -0.055 [-0.098, -0.015] | -9.1 [-28.0, +10.1] |
| flow CVaR - mean | -0.055 [-0.095, -0.018] | -1.6 [-10.7, +9.2] |

Final verdict at p0.15:
- **The pre-registered comparison, mix mean+std - det, over time:** +0.08 [-0.03, +0.19] (seed 0, pairs 100-199) -> +0.04 [-0.04, +0.12]
  (seeds 0+1, pairs 100-199) -> **+0.005 [-0.048, +0.060]** (seeds 0+1, all 200 pairs). The early lead regressed to zero.
- **H1:** not supported. Neither stochastic head beats det; flow's worst-10% cost is higher than det's (+21.7 [+3.6, +38.7]).
- **H2:** not supported. CVaR lowers success by 5.5 points for both heads (CIs exclude 0), with no measurable gain in worst-10% cost.
  Same size on fresh pairs 300-399 alone (mix -0.055 [-0.110, +0.000], p ~ 0.06; flow -0.060 [-0.105, -0.015], p ~ 0.01): flow clears 0 there
  on its own, mix sits on 0. Recheck note (a separate 100,000-resample bootstrap, used only for p): approximate p 0.009 (mix), 0.005 (flow), all 200 pairs;
  both survive Holm over the five final comparisons (adjusted 0.034, 0.026), but not a correction over all 12 CVaR tests in the project
  (x12: 0.10, 0.06). Its own CI endpoints differ slightly from the tables (e.g. flow [-0.092, -0.018]); every CI quoted elsewhere is from
  `results/final-p015/tables.md`.
- **Caveat:** each seed's heads were trained once, so the CIs cover pairs and episodes but not training-run variation.
- Figures: main H1/H2 figure `results/final-p015/figs/final_forest_success.png` (paired differences over the same 200 pairs).
  Second figure `results/final-p015/figs/final_p015_cells.png`, caption: "p = 0.15, final: pairs 100-199 + 300-399, seeds 0 + 1 (400
  episodes per cell). Per-cell 95% CIs. Comparisons are paired over the same 200 pairs and are much tighter; see the paired-difference plot."

## Caveats to state on the slide

- Two training seeds (p0.15 and p0; p0.05 seed 0 only), one eval seed per training seed; 100 pairs per cell (final p0.15: 200 pairs).
- One training run per seed: CIs do not include training-run variation.
- det is fine-tuned on kicked data; the pretrained row is a separate baseline.
- Kick exposure: realized full-kick rates per cell are in `kick_check.md`; heads compared only where
  the CIs overlap (spec section 5).
