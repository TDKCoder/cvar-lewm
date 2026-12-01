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

Test: paired success difference (stochastic head with the mean score) − det, per p; the trend from
p = 0 to 0.15. Source: `results/main-s0/figs/diffs.csv` (+ seed 1 when run), figure `success_vs_p.png`.

| p | flow mean − det | mix mean − det | det − ref (sanity: fine-tuned det vs pretrained) |
|---|---|---|---|
| 0 | TBD | TBD | TBD |
| 0.05 | TBD | TBD | TBD |
| 0.15 | −0.06 [−0.17, +0.05] | +0.04 [−0.05, +0.13] | 0.00 [−0.10, +0.10] (worst-10% −72.9 [−131.9, −8.9]) |

p = 0.15 cells (seed 0, 100 pairs; `aggregate.py` VERIFY PASS on the 700 episodes, 2026-12-01 03:55): success
det 45.0 [35, 55], mix mean 49.0 [39, 59], mix mean+std 53.0 [43, 63], mix CVaR 44.0 [34, 54], flow mean 39.0
[30, 49], flow mean+std 37.0 [28, 47], flow CVaR 33.0 [24, 42]; pretrained ref (seed 0) 45.0 [35, 55].
Differences from `analysis/main_grid.py` (cross-checked against aggregate.py, CHECK_MAIN_GRID PASS).

Verdict (one line): TBD (p = 0.15 alone: no stochastic head is ahead of det; flow CVaR is behind it,
−0.12 [−0.22, −0.02]).

## H2: for a fixed head, CVaR lowers worst-10% cost and failure at a small cost in mean success

Test: paired CVaR_0.25 − mean within each head, per p: worst-10% final cost (want < 0), success
(want ≥ −small; failure rate = 1 − success). Plus mean+std − mean as the simpler risk score.
Source: `results/main-s0/figs/diffs.csv`, figure `forest_worst10.png`, `forest_success.png`.

| p | flow: Δ worst-10% | flow: Δ success | mix: Δ worst-10% | mix: Δ success |
|---|---|---|---|---|
| 0 | TBD | TBD | TBD | TBD |
| 0.05 | TBD | TBD | TBD | TBD |
| 0.15 | +3.1 [−22.6, +28.9] | −0.06 [−0.13, +0.01] | −27.5 [−108.3, +55.7] | −0.05 [−0.14, +0.03] |

Ablation (flow, p = 0.15, seed 0; `results/ablate-p015/`): n_euler = 1 (Proposition 2: few-step flow
collapses toward the mean, so CVaR should do little) and CVaR alpha in {0.1, 0.25, 0.5}.

| cell | success | worst-10% | Δ vs flow mean (success; worst-10%) |
|---|---|---|---|
| mean@n1 | TBD | TBD | TBD |
| cvar0.25@n1 | TBD | TBD | TBD |
| cvar0.1 | TBD | TBD | TBD |
| cvar0.5 | TBD | TBD | TBD |

Verdict (one line): TBD (p = 0.15 alone: inconclusive; CVaR does not lower the worst-10% cost of either
head, and costs 5-6 points of success, CIs include 0).

## H3: predicted spread tracks realized spread

Test: from 62 fixed (state, 25-action plan) items (kick-check pairs 0-99, not grid pairs), 32 true
simulator rollouts per item vs S predicted futures from the planner's own rollout: energy score in
latent space (lower is better; floor = truth-split ES of a perfect model), coverage of the central 80%
predicted cost interval by the true costs, Spearman(predicted cost std, true cost std) across items.
Source: `results/h3/` (copied from `runs/h3-score`, independently re-checked by `analysis/h3_check.py`).

Numbers: score.py's outputs (`results/h3/score/`), every one reproduced per item and in summary by the
independent check (`results/h3/check/`, H3_CHECK PASS 2026-12-01). p = 0.15 heads only so far.

| head (weights) | p | S | ES [CI] | 80% coverage [CI] | Spearman [CI] | spread ratio |
|---|---|---|---|---|---|---|
| det (epoch 2/5) | 0.15 | 1 | 9.40 [8.55, 10.26] | 0 (point prediction) | n/a (no spread) | 0 |
| mix (epoch 6/9) | 0.15 | 32 | **6.85** [6.18, 7.55] | **0.46** [0.40, 0.51] | **0.81** [0.69, 0.88] | 0.61 |
| flow (epoch 20/20) | 0.15 | 32 | 7.73 [6.93, 8.59] | 0.36 [0.31, 0.40] | 0.62 [0.45, 0.76] | 0.47 |
| flow (epoch 40/40, main-s0) | 0.15 | 32 | 7.94 [7.09, 8.87] | 0.35 [0.30, 0.40] | 0.55 [0.37, 0.70] | 0.43 |
| reference: perfect model | | 32 | floor 5.24 (truth-split) | **0.75** (not 0.80, see below) | | 1 |
| p = 0, 0.05 heads | | | TBD (main-s0 weights; scored on the worker as they appear) | | | |

Paired over the 62 items (A − B, 95% bootstrap CI over items), S = 32:
- mix − flow (20 ep): ES −0.88 [−1.27, −0.50], coverage +0.10 [+0.03, +0.17], Spearman +0.18 [+0.05, +0.32].
- flow 40 ep − flow 20 ep: ES +0.20 [−0.13, +0.54], Spearman −0.07 [−0.22, +0.08] (more epochs: no gain).
- every stochastic head − det: ES −1.5 to −2.5, all CIs below 0.

How to read the H3 numbers (from the independent check):
- **Coverage target at finite S.** With S = 32 predicted costs and the interval [q_0.1, q_0.9] (linear
  interpolation), a perfectly calibrated model covers 75% of true outcomes, not 80% (with S = 8: 62%;
  checked on the truth itself, 16 true costs covering the other 16: 0.72 vs 0.71 expected). Compare to 0.75.
- **Energy score depends on S.** The spec's ES (spread term over all S² pairs, diagonal included) is
  biased upward at small S: S = 8 vs 32 differences are mostly that bias (flow: V 8.09 vs 7.73, unbiased
  U 7.73 vs 7.64). Compare ES only at equal S (here 32); the unbiased floor is 4.92.
- **Sampling noise is not in the CIs.** The CIs resample items with the predicted samples fixed. Redrawing
  the model's noise moves Spearman by up to 0.06 (mix 0.81 -> 0.75; flow 0.62 -> 0.64), coverage by ~0.01.

Verdict (p = 0.15, one line): partly supported. Predicted spread ranks the items by true spread
(Spearman 0.81 mix, 0.62 flow, CIs well above 0), but both heads are under-dispersed (spread ratio
0.47-0.61; coverage 0.36-0.46 vs 0.75 for a perfect model). mix is better calibrated than flow on all
three metrics (paired).

## Caveats to state on the slide

- One training seed (seed 1: TBD), one eval seed per training seed; 100 pairs per cell.
- det is fine-tuned on kicked data; the pretrained row is a separate baseline.
- Kick exposure: realized full-kick rates per cell are in `kick_check.md`; heads compared only where
  the CIs overlap (spec section 5).
