# Talk outline: CVaR-LeWM (Thu Dec 3)

Draft 2026-12-01 (Claude), for Rohan to edit. 12 slides + title. Every number is copied from a verified
file (path in brackets) or from `docs/results-onepager.md`, which names its sources. Seed 0 unless it says
"seed 1" or "pooled"; 100 eval pairs per cell, 95% pair-bootstrap CIs. **Figure status:** "exists" = file in `results/`; "to make" =
listed at the end.

---

## 1. Problem: a deterministic world model plans for an outcome that never happens

- LeWM plans with CEM in a frozen JEPA latent space; its predictor is trained with
  `E||f(z_t, a_t) - z_{t+1}||^2`, so it predicts `E[z_{t+1} | z_t, a_t]`.
- Under stochastic contact (a push sends the block left *or* right), that mean sits between the outcomes,
  and a mean-cost planner can't tell "always works" from "fails half the time".
- Question: does a *stochastic* latent predictor help planning when the **dynamics** are noisy, and does
  it help more with a **tail-risk** (CVaR) objective?

Figure (to make): cartoon of two outcome modes with the deterministic prediction between them.

## 2. Method: three predictor heads on one trunk, scored by mean, mean+std or CVaR

- Frozen LeWM encoder; shared trunk = LeWM's predictor (action encoder + ARPredictor, from pretrained
  weights). Heads differ only on the trunk output: **det** (linear readout, 10.98M params), **mix** (K = 8
  winner-take-all readouts, 11.25M, +2.4%), **flow** (velocity MLP, 11.78M, +7.2%; 4 Euler steps)
  [decisions 2026-11-14].
- S = 8 sampled futures per CEM candidate; cost `c^(s) = ||z_H^(s) - z_g||^2`; score = mean,
  mean + 1·std, or `CVaR_0.25` = mean of the `ceil(0.25 S) = 2` largest samples.
- Common random numbers: all candidates in a CEM iteration share the sample noise, so score
  differences reflect the actions, not sampling luck.

Figure (to make): pipeline diagram (encoder -> trunk -> head -> S rollouts -> score -> CEM).

## 3. Three propositions (midterm report) and where the data meets them

- **P1, deterministic rollouts ignore spread.** `E C(a) = ||mu(a) - z_g||^2 + tr Sigma(a)`. Head D's
  rollout, the H-fold composition of the conditional mean `m`, equals `mu` for H = 1 but in general not
  for H >= 2. Its score has no `tr Sigma` term, so it under-charges exactly the plans whose outcomes vary
  most.
  -> *Data:* det predicts zero spread (H3 coverage 0, ES 9.40 vs mix 6.85 at p0.15), so it cannot rank plans
  by spread. At p0.15 the one spread-aware score that edges past it is mix mean+std, +0.08 [−0.03, +0.19].
- **P2, one Euler step returns the mean.** With the optimal field `v*(z, tau, h) = E[z_{t+1} - eps |
  z^tau = z, h]`, the one-step sample `eps + v*(eps, 0, h) = m(h)` for every `eps`: head D's prediction.
  As n -> infinity the Euler samples converge to `p(z_{t+1} | h)`. Few steps under-disperse (1-D toy,
  exact field: sample std 0 / 0.63 / 0.94 / 0.98 at n = 1 / 2 / 4 / 8, target 1.005).
  -> *Data:* H3: flow at n = 4 predicts 0.40-0.47 of the true spread (coverage 0.31-0.36 vs 0.75). That is
  far below the toy's 0.94 at n = 4, so few steps are not the whole story. **Sweep over n (CPU):** the
  spread ratio at p0.15 goes 0.27 / 0.43 / 0.53 at n = 1 / 4 / 32. It flattens near 0.5, so the step count is not
  the main cause. The trained field is not P2's optimal field: at n = 1 it still passes 27-36% of the true
  spread through from the starting noise. The claim covers the trained flow head, over a 5-step rollout
  (the truth has no per-step data) [`results/h3/euler/euler_steps.csv`].
  **Training length:** the one 40-vs-20-epoch difference that clears 0 is at n = 1, -0.053 [-0.100, -0.006]
  (alt seeds: -0.052 [-0.100, -0.006]): toward 0, the direction P2 predicts as the trained field approaches
  the optimal one. It barely clears 0 and is one of six step counts, so call it a hint. At n >= 2 the alt seeds
  put the difference at -0.03 to -0.01: no change.
  *Talk point:* longer training lowers val loss (0.312 -> 0.297) and moves the tau = 0 field toward the theory,
  but doesn't widen the spread; the training loss isn't a calibration metric
  [`results/h3/euler/epochs_40_vs_20.csv`]. Mix, which P2 does not cover, is also narrow
  (0.61-0.69). Ablation: the n = 1 cells test less spread, not zero spread (slide 10).
- **P3, the CVaR estimate is biased low.** With S i.i.d. samples, the mean of the `ceil(alpha S)` largest
  has expectation <= `CVaR_alpha` and converges as S -> infinity (13% / 7% / 4% low at
  S = 4 / 8 / 16: the midterm's 1-D toy).
  **The bias is small; the noise isn't** (Gaussian outcomes, spread sigma, 400k draws):

  | S = 8 estimator | E − mu | sd | | S = 32 CVaR_0.25 |
  |---|---|---|---|---|
  | mean | 0 | 0.35 sigma | | E − mu = 1.24 sigma (target 1.27) |
  | mean+std | 0.90 sigma | 0.43 sigma | | sd 0.25 sigma |
  | CVaR_0.25 (top 2) | 1.14 sigma (target 1.27) | 0.50 sigma | | |
  | CVaR_0.5 (top 4) | 0.73 sigma (target 0.80) | 0.41 sigma | | |

  -> *Data:* the grid's CVaR_0.25 at S = 8 is ~10% short of the true penalty **for Gaussian outcomes
  with mean 0, where the whole value is the risk term**. (Both 7% and ~10% say the estimate is low; how low
  depends on the shape of the distribution.) It is also 1.4x as noisy as the mean,
  and CEM's argmin amplifies the noise. The S = 32 cells halve the noise (slide 10).

Figure (exists): `results/h3/euler/spread_vs_euler.png` (spread ratio vs n, 1-D toy overlaid).

## 4. Environment and kick calibration

- Stochastic PushT: each step, with probability p in {0, 0.05, 0.15}, a pose kick to the T-block
  (5-20 px, ±10°, "medium"); physics randomization **off** for the whole grid.
- Kick size chosen before any head was trained. **Spread study** (open loop, 50 pairs): medium gives
  success 1.000 / 0.854 / 0.604 at p = 0 / 0.05 / 0.15, with median block error 16.8 px at p = 0.15.
  That is just inside the 20 px success radius, so outcomes straddle success and failure.
  **Closed-loop check** (pretrained LeWM): p0.15 costs +0.32 [+0.18, +0.48] success [decisions 2026-11-13].
- Realized full-size kick rate is reported next to p everywhere. It is ~0.8 p (some kicks hit the agent
  or a wall and are scaled back), and it is comparable across heads in every cell
  [`results/main-s0/figs/kick_check.csv`].

Figure (exists): `results/phase0/spread/spread_ecdf.png` (final block error by kick size and p).

## 5. Training the heads

- Data: noisy-expert replay + a weak policy in the kicked env, ~494k steps per p, encoded once by the
  frozen encoder. **One head per p** (a pooled model can't tell p apart).
- Recipe: ≤ 40 epochs, early stopping (patience 3) on val, best-val weights.
- Chosen epoch / epochs run [`results/main-s0/training_summary.txt`]: det 20/23, 4/7, 2/5; mix 8/11,
  8/11, 6/9 (p = 0, 0.05, 0.15).
- **Flow hit the 40-epoch cap at every p:** val loss fell 2.60% / 0.97% / 1.02% over the last 5 epochs
  (p = 0 / 0.05 / 0.15). But longer training did not widen the spread. At p0.15, 40 vs 20 epochs: spread
  ratio 0.43 vs 0.47 at n = 4 and 0.53 vs 0.57 at n = 32 (paired CIs cover 0). Validation loss kept
  improving while the spread didn't [`results/h3/euler/epochs_40_vs_20.csv`].

- **Seed 1 (p0.15, p0):** flow at p0.15 stopped early (epoch 32 of 35), so it did not hit the cap there.

Figure (exists): `results/talk-figs/val_loss_vs_epoch.png`.

## 6. Baseline: the reference row and the fine-tuned det head

- Pretrained LeWM (seed 0): success 86 / 74 / 45% at p = 0 / 0.05 / 0.15; kicks cost it 39 points
  from p0 to p0.15 (paired, seeds 0+1: +0.39 [+0.31, +0.48]).
- The fine-tuned det head is a strong baseline: 94 / 79 / 45%. It beats pretrained at p = 0
  (+0.08 [+0.01, +0.15]); at p0.15 it ties in success (0.00 [−0.10, +0.10]) but has a lower worst-10% cost
  (−72.9 [−131.9, −8.9]).
- So every stochastic head is compared against det, not against pretrained LeWM.

Figure (exists): `results/main-s0/figs/success_vs_p.png` (ref row dashed black; can be shared with slide 7).

## 7. H1: do stochastic heads match det at p = 0 and pull ahead as p grows?

- **Flow: no.** It is below det at p = 0 (−0.06 [−0.12, −0.01]) and p = 0.05 (−0.16 [−0.25, −0.07])
  with the mean score.
- **Mix: inconclusive.** It matches det at p = 0 (−0.02 [−0.08, +0.04]) and is ahead at p0.15
  (mean +0.04 [−0.05, +0.13]; its best score, mean+std, +0.08 [−0.03, +0.19], picked post hoc).
  Difference-in-differences p0 -> p0.15: +0.06 [−0.05, +0.17] (mean), +0.12 [−0.01, +0.25] (mean+std).
- **Seeds 0+1 pooled (p0.15):** the promised number, mix mean+std - det, is **+0.04 [-0.04, +0.12]** (seed 1 alone
  +0.00 [-0.10, +0.10]; seed 0 was +0.08). Mix mean - det +0.04 [-0.03, +0.11], flow mean - det -0.04 [-0.12, +0.04]
  [`results/main-s1/tables/tables.md`].
- Verdict: not supported for flow; inconclusive for mix. The sign is the same in both seeds, but the interval includes 0.

- **Final p0.15, for the report (pairs 100-199 + 300-399, seeds 0+1, 200 pairs x 2):** mix mean+std - det +0.005 [-0.048, +0.060]; it went
  +0.08 (seed 0) -> +0.04 (seeds 0+1, pairs 100-199) -> +0.005 (all pairs): the early lead regressed to zero. mix mean - det +0.028 [-0.020, +0.075];
  flow mean - det -0.033 [-0.087, +0.022], worst-10% cost +21.7 [+3.6, +38.7]. H1 not supported [`results/final-p015/tables.md`].

Figures (exist): main, for the report: `results/final-p015/figs/final_forest_success.png`; `results/final-p015/figs/final_p015_cells.png` (caption on
slide 8); `results/main-s0/figs/success_vs_p.png`, `results/main-s0/figs/forest_success.png`,
`results/talk-figs/success_vs_p_pooled.png`, `results/talk-figs/forest_success_pooled.png`.

## 8. H2: does CVaR lower the tail for a fixed head?

- CVaR_0.25 − mean never lowers worst-10% cost with a CI excluding 0 (2 heads × 3 p). Mix at p = 0 is
  *worse* (+50.0 [+0.2, +115.7]).
- It costs mix 5-11 points of success (p0.05: −0.11 [−0.20, −0.02]). The one favorable cell, flow at
  p0.05 (+0.10 [+0.01, +0.19]), is about what chance gives across 12 tests (2 heads × 3 p × 2 metrics).
- At p0.15: flow −0.06 [−0.13, +0.01] success, +3.1 [−22.6, +28.9] worst-10%; mix −0.05 [−0.14, +0.03],
  −27.5 [−108.3, +55.7] [`results/main-s0/tables/tables.md`].
- **Pooled (seeds 0+1), NOT pre-registered:** CVaR - mean at p0.15: mix success -0.06 [-0.12, +0.01], worst-10% cost -13 [-52, +35];
  flow -0.05 [-0.11, +0.01], -1 [-14, +15]. At p0, CVaR lowers mix success in both seeds (pooled -0.06 [-0.10, -0.02]).
- **Final p0.15 (200 pairs x 2 seeds):** CVaR lowers success by 5.5 points for both heads (mix -0.055 [-0.098, -0.015], flow -0.055
  [-0.095, -0.018]; CIs exclude 0), with no measurable gain in worst-10% cost (mix -9.1 [-28.0, +10.1], flow -1.6 [-10.7, +9.2]).
  Same size on fresh pairs 300-399 alone (mix -0.055 [-0.110, +0.000], p ~ 0.06; flow -0.060 [-0.105, -0.015], p ~ 0.01): flow clears 0 there
  on its own, mix sits on 0. Recheck note (a separate 100,000-resample bootstrap, used only for p): approximate p 0.009 (mix), 0.005 (flow), all 200 pairs;
  both survive Holm over the five final comparisons (adjusted 0.034, 0.026), but not a correction over all 12 CVaR tests in the project
  (x12: 0.10, 0.06). Its own CI endpoints differ slightly from the tables (e.g. flow [-0.092, -0.018]); every CI quoted elsewhere is from
  `results/final-p015/tables.md`.
- Verdict: Not supported: CVaR lowers success by 5.5 points for both heads at p0.15 (200 pairs x 2 seeds), with no measurable gain in
  worst-10% cost; 32 samples didn't change that (seed 0).

Figures (exist): main H1/H2 figure `results/final-p015/figs/final_forest_success.png` (paired differences over the same 200 pairs).
  Second figure `results/final-p015/figs/final_p015_cells.png`, caption: "p = 0.15, final: pairs 100-199 + 300-399, seeds 0 + 1 (400
  episodes per cell). Per-cell 95% CIs. Comparisons are paired over the same 200 pairs and are much tighter; see the paired-difference plot."
Also: `results/final-p015/figs/final_forest_worst10.png`, `results/main-s0/figs/forest_worst10.png`,
`results/talk-figs/forest_worst10_pooled.png`.

## 9. H3: does the predicted spread track the real spread?

- Truth: 62 fixed (state, 25-action plan) items, 32 simulator rollouts each, encoded, vs 32 predicted
  futures. Scores: energy score (lower is better), coverage of the predicted 80% cost interval
  (perfect model at S = 32: **0.75**, not 0.80), and Spearman of predicted vs true cost std.
- **Ranking: yes.** Where there is noise, predicted spread orders items by true spread: mix Spearman 0.81
  at p0.05 and p0.15; flow 0.47-0.62.
- **Size: no.** Both heads are too narrow, with spread ratio 0.40-0.69 and coverage 0.31-0.49 vs 0.75.
  At p = 0 they are 8-10× too wide. Mix beats flow on all three metrics at p0.05 and p0.15 (paired).
- Verdict: partly supported. Independent re-implementation: PASS on all 10 heads
  [`results/h3/check/`].

- **Seed 1 repeats it:** spread ratio at p0.15: mix 0.63 (seed 0: 0.61), flow 0.45 (0.43); coverage mix 0.436, flow 0.350.
  Second training run, same 62 items [`results/h3/seed1/h3_by_seed.md`].

Figure (exists): `results/talk-figs/h3_spread_coverage.png` (seeds 0 and 1, perfect-model lines at 1 and 0.753).

## 10. Ablation and seed 1: predictions written before the results (both in)

- **Resolution:** 100 pairs, paired CI about ±0.10, so only gaps of about 0.12 or more can show. Smaller
  gaps in the predicted direction are "consistent with", not confirmed.
- **P2 (n = 1):** flow mean@n1 near det (45%). flow cvar@n1 = flow mean@n1, since the samples
  collapse. A large gap between the two means the learned field still uses eps at tau = 0 (a finding).
  - *Added ~20:48, after the Euler sweep (20:40, before the ablation runs):* n=1 does not collapse the samples
    (spread ratio 0.27 vs 0.43 at n=4, p0.15), so the n=1 cells test less spread, not zero spread. A cvar@n1 vs
    mean@n1 gap is not evidence against P2.
- **P3 / noise:** if CVaR@S32 beats CVaR@S8 (flow 33%, mix 44%) and reaches the S = 8 mean (flow 39%,
  mix 49%), estimator noise was hiding the risk signal. If it is about the same, what's left is the narrow
  spread (H3) or that risk aversion doesn't pay here. Flow CVaR_0.5@S8 should sit between 39% and 33%
  if noise is the story.
- **Seed 1:** mix mean+std − det at p0.15 (seed 0: +0.08 [−0.03, +0.19]) is reported pooled over both
  seeds, whatever seed 1 shows.

- **What came out (p0.15, 100 pairs; every gap is below the 0.12 we can see):**
  - flow mean@n1 is 35%, not near det (45%): -0.10 [-0.21, +0.01]. It is the flow head's own mean prediction, so this is a hint
    that flow's gap to det is in the model, not in the sampling or the score. cvar@n1 vs mean@n1: 34 vs 35, -0.01 [-0.10, +0.08].
  - S = 32 did not help CVaR: flow 35 vs 33 (+0.02 [-0.06, +0.10]), mix 44 vs 44 (0.00 [-0.09, +0.09]). Neither reaches
    the S = 8 mean (39, 49). By the written rule, neither bias nor noise explains H2: no gain we can see (CIs allow up to +0.10).
  - flow CVaR_0.5 "between 39% and 33%": untestable at n = 100 (that window is below the resolution); it got 33%.
  - Seed 1: mix mean+std - det at p0.15 is +0.00 [-0.10, +0.10]; pooled +0.04 [-0.04, +0.12].

- **Spread-corrected planning (job A, p0.15, seed 0):** scale the predicted spread so it matches the true one (mix kappa 1.15, flow 1.3; fitted and
  measured on the same 62 H3 items). CVaR@k vs mean@k: mix 31 vs 52 (-0.21 [-0.31, -0.11]), flow 24 vs 33 (-0.09 [-0.17, +0.00]). CVaR@k vs CVaR at
  kappa 1: mix 31 vs 44 (-0.13 [-0.22, -0.04]), flow 24 vs 33 (-0.09 [-0.19, +0.00]). CVaR scored lower, so there is no support for "the narrow spread was hiding its value".
  Limit: scaling moves rollouts off the training data, so the drop may not be only about risk aversion.

Source: `docs/EXPERIMENTS.md`, "Predictions for ablate-p015 and seed 1 (written before the results)" and
"Ablation, p0.15, seed 0 (ablate-p015)".
Results: `results/ablate-p015/`, `analysis/main_grid.py --ablate`.
Figures (exist): `results/ablate-p015/figs/ablation_cells.png`, `ablation_forest_success.png`,
`results/spread-kappa/figs/kappa_cells.png`, `results/spread-kappa/figs/kappa_forest_success.png`, `results/spread-kappa/figs/kappa_forest_worst10.png`.

## 11. What worked, what didn't, why (our reading)

- **Worked:** the pipeline. Fine-tuning on kicked data gave a strong det head. Mix learned a spread that
  *ranks* risk correctly (Spearman 0.81). Every number was re-derived by independent code.
- **Didn't:** flow underperforms det at low p, and CVaR does not buy tail safety at S = 8.
- **Why (hypotheses):** the predicted spread is roughly half the true spread. We thought that made CVaR too mild, but
  with the spread corrected (job A, slide 10) CVaR scored lower, not higher: no support for that idea. The scaling
  may also distort the rollouts, so the idea is not ruled out. More Euler steps do not fix it (0.27 at n = 1,
  0.53 at n = 32) and doubling training did not either. What is left is the trained flow head, over a 5-step
  rollout; the trained field is not P2's optimal field (at n = 1 it still passes 27-36% of the true spread
  through from the starting noise). CVaR_0.25 at S = 8
  averages 2 samples and is biased low (P3, ~7% in the 1-D toy, ~10% for Gaussian outcomes).

Figure: none (or a 3-row summary table).

## 12. Limitations

- Two training seeds at p0.15 and p0 (p0.05: seed 0 only), one eval seed each; 100 pairs per cell, so differences under
  ~8-10 points are not detectable (final p0.15: 200 pairs, about +-5). One training run per seed: the CIs do not include training-run
  variation.
- Many comparisons (12 CVaR − mean tests alone), mostly uncorrected. The final H2 result is the exception: both heads, the same
  size on fresh pairs 300-399 (clearing 0 there for flow; mix sits on 0), and it survives Holm over the five final comparisons. Other single
  significant cells remain weak evidence.
- One environment (PushT), one kick type, physics randomization off. TwoRoom and drag/mass cut for
  budget.
- H3 is open-loop on fixed plans; its CIs ignore the model's own sampling noise (moves Spearman by ≤ 0.06).
- Flow capped at 40 epochs (more epochs did not widen the spread); mix/det stopped early on val loss, which
  may not track planning success. The flow-spread result is for a 5-step rollout, not a single step.

## 13. Next steps

- Retest CVaR with a spread that is trained to be right, not scaled afterwards.
- Sweep S in {8, 16, 32} and alpha with a calibrated head. Check H = 1 spread (needs new one-step truth).
- Closed-loop risk metrics (collision/failure under kicks) beyond final cost; TwoRoom.

---

## Figures to make (none needs GPU)

| slide | figure | source |
|---|---|---|
| 1 | outcome-modes cartoon | draw |
| 2 | pipeline diagram | draw |
| 5 | val loss vs epoch (exists) | `results/talk-figs/val_loss_vs_epoch.png` |
| 9 | coverage and spread ratio, both seeds (exists) | `results/talk-figs/h3_spread_coverage.png` |
| 3, 9 | spread ratio vs Euler steps n (exists) | `results/h3/euler/spread_vs_euler.png` |
| 10 | ablation cells + forest (exist) | `results/ablate-p015/figs/` |
| 10 | spread-corrected planning, 3 figures (exist) | `results/spread-kappa/figs/` |
