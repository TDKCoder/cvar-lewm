# Talk outline: CVaR-LeWM (Thu Dec 3)

Draft 2026-12-01 (Claude), for Rohan to edit. 12 slides + title. Every number is copied from a verified
file (path in brackets) or from `docs/results-onepager.md`, which names its sources. Seed 0 only, 100
eval pairs per cell, 95% pair-bootstrap CIs. **Figure status:** "exists" = file in `results/`; "to make" =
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

## 3. Three propositions (what the theory predicts)

The repo has no written version of the three propositions; these are Claude's reading of how the spec
and decisions use them. **Replace with your statements.**
- **P1 (det = conditional mean):** the L2 optimum is `E[z_{t+1} | z_t, a_t]`, so a det head plus a
  mean cost is blind to spread, and any cost of its single prediction ignores the tail.
- **P2 (1-step flow = det):** with one Euler step from `eps`, `z = eps + v(eps, 0)`. At `tau = 0` the
  interpolant is pure noise, independent of `z_{t+1}`, so the optimal velocity is `E[z_{t+1}] - eps`
  and the "sample" is the conditional mean. CVaR then has nothing to work with (the ablation tests this).
- **P3 (CVaR from S samples):** the estimator is the mean of the `ceil(alpha S)` largest of S samples.
  At S = 8 that is 2 samples for alpha = 0.25 and the max for alpha = 0.1, so it is noisy and biased.
  More samples should help *if* the predicted spread is right (the ablation's S = 32 cells).

Figure: none (equations).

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
- **Flow hit the 40-epoch cap at every p and was still improving:** val loss fell 2.60% / 0.97% / 1.02%
  over the last 5 epochs (p = 0 / 0.05 / 0.15), with a new best in 4-5 of 5 epochs. The flow head is
  likely under-trained.

Figure (to make): val loss vs epoch per head (from `runs/*/train/*/metrics.jsonl`).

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
- Verdict: not supported for flow; inconclusive for mix. The sign is right, but at n = 100 the CIs are
  about ±0.10.

Figure (exists): `results/main-s0/figs/success_vs_p.png`; backup `forest_success.png`.

## 8. H2: does CVaR lower the tail for a fixed head?

- CVaR_0.25 − mean never lowers worst-10% cost with a CI excluding 0 (2 heads × 3 p). Mix at p = 0 is
  *worse* (+50.0 [+0.2, +115.7]).
- It costs mix 5-11 points of success (p0.05: −0.11 [−0.20, −0.02]). The one favorable cell, flow at
  p0.05 (+0.10 [+0.01, +0.19]), is about what chance gives across 12 tests (2 heads × 3 p × 2 metrics).
- At p0.15: flow −0.06 [−0.13, +0.01] success, +3.1 [−22.6, +28.9] worst-10%; mix −0.05 [−0.14, +0.03],
  −27.5 [−108.3, +55.7] [`results/main-s0/tables/tables.md`].
- Verdict: not supported at S = 8.

Figure (exists): `results/main-s0/figs/forest_worst10.png`.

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

Figure (to make): coverage and spread ratio per head × p, with the perfect-model line at 0.75 / 1.

## 10. Ablation: few samples or too-narrow spread? (placeholder, runs tonight)

- Cells (flow and mix, p0.15, seed 0): flow mean and CVaR at 1 Euler step (P2: should act like det);
  flow CVaR alpha 0.5; **CVaR_0.25 at S = 32 for flow and mix** (P3).
- Read-out: if CVaR@S32 − mean improves on CVaR@S8 − mean, sample count was the bottleneck; if not,
  the narrow spread (slide 9) is.
- Numbers: TBD [`results/ablate-p015/`, `analysis/main_grid.py --ablate`].

Figure (to make tomorrow): `ablation_cells.png`, `ablation_forest_success.png`.

## 11. What worked, what didn't, why (our reading)

- **Worked:** the pipeline. Fine-tuning on kicked data gave a strong det head. Mix learned a spread that
  *ranks* risk correctly (Spearman 0.81). Every number was re-derived by independent code.
- **Didn't:** flow underperforms det at low p, and CVaR does not buy tail safety at S = 8.
- **Why (hypotheses, not tested):** the predicted spread is ~half the true spread, so the "tail" CVaR sees
  is too mild to change plans. Flow is under-trained (still improving at the cap). Two samples
  (CVaR_0.25 at S = 8) is a noisy score that can only hurt CEM's ranking. The ablation tests the third.

Figure: none (or a 3-row summary table).

## 12. Limitations

- One training seed and one eval seed; 100 pairs per cell, so differences under ~8-10 points are not
  detectable. Seed 1 is TBD.
- Many comparisons (12 CVaR − mean tests alone), with no correction: single significant cells are weak
  evidence.
- One environment (PushT), one kick type, physics randomization off. TwoRoom and drag/mass cut for
  budget.
- H3 is open-loop on fixed plans; its CIs ignore the model's own sampling noise (moves Spearman by ≤ 0.06).
- Flow capped at 40 epochs; mix/det stopped early on val loss, which may not track planning success.

## 13. Next steps

- Seed 1 (`main-s1-lite`, tonight) to firm up H1 for mix.
- Calibrate the spread (temperature on flow noise or mixture weights, fit on H3 truth), then retest CVaR.
- Train flow longer; sweep S in {8, 16, 32} and alpha with a calibrated head.
- Closed-loop risk metrics (collision/failure under kicks) beyond final cost; TwoRoom.

---

## Figures to make (none needs GPU)

| slide | figure | source |
|---|---|---|
| 1 | outcome-modes cartoon | draw |
| 2 | pipeline diagram | draw |
| 5 | val loss vs epoch, per head and p | `runs/main-s0/train/*/metrics.jsonl`, `runs/train-p0.15-s0-es/*/metrics.jsonl` |
| 9 | coverage and spread ratio per head × p, perfect-model reference | `results/h3/check/h3_check.csv` |
| 10 | ablation cells + forest | `analysis/main_grid.py --ablate` after tonight's job |
