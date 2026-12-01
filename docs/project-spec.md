# CVaR-LeWM project spec

Source of truth for *what* we build and *how we judge it*. The proposal (`docs/proposal/proposal.tex`)
is the promise to the course; this file is the working version. Log deviations in `docs/decisions.md`.

## 1. Question

Does a stochastic latent predictor improve JEPA planning when the **dynamics** are stochastic, and
does it help more when the planner optimizes **tail** cost instead of mean cost?

Why the deterministic head fails: LeWM's predictor minimizes `E || f(z_t, a_t) - z_{t+1} ||^2`, whose
minimizer is `E[z_{t+1} | z_t, a_t]`. If a push sends the block left or right with similar
probability, the prediction lands between the two outcomes, where no real outcome is.

## 2. Environments

Built on `stable-worldmodel` (the platform LeWM uses). Implement as wrappers in `cvar/envs/`.

| Env | Stochasticity | Levels |
|---|---|---|
| PushT | per step, with prob `p`, a random pose kick to the T-block (random direction and length, small random rotation; applied before the step). Separately, flag `randomize_physics`: per episode, resample ground drag and block mass. Definitions in `docs/decisions.md` (2026-11-12) | `p in {0, 0.05, 0.15}`, `randomize_physics` off; secondary: on at `p in {0, 0.15}` |
| TwoRoom | a slip region near the door adds action noise (Gaussian, fixed std) inside the region | off / on |

Requirements:
- `p = 0` (and slip off, `randomize_physics` off) reproduces the original env **bit-for-bit** for a fixed seed. Unit test it.
- Kick draws `(u, theta, d, rho)` happen every step whatever p is, and fire iff `u < p`, so the
  kicked steps at p = 0.05 are a subset of those at p = 0.15 (paired comparisons). Unit test it.
- All randomness flows from one seeded `np.random.Generator` per env instance, so the same
  `(env_seed, actions)` gives the same trajectory. Unit test it.
- Ranges (impulse magnitude, friction, mass, slip std) live in a config file, not in code. Pick them
  in Phase 0 so that at `p = 0.15` an expert-ish open-loop plan visibly diverges, and record the
  choice with a figure in `docs/decisions.md`.

## 3. Models

All heads share the frozen LeWM encoder `E_phi` from the pretrained checkpoint
(`quentinll/lewm-pusht`, `quentinll/lewm-tworooms`). Pre-encode every dataset to latents once
(`cvar/data/encode.py`), then train heads on cached `(z_t, a_t, z_{t+1})` tuples.

| Head | Training objective | Sampling |
|---|---|---|
| Deterministic (baseline) | `|| f(z_t,a_t) - z_{t+1} ||^2` (same as LeWM, retrained on our data) | one future |
| K-head mixture (Branch-JEPA style) | winner-take-all: `min_k || f_k(z_t,a_t) - z_{t+1} ||^2` plus a small all-heads term to avoid dead heads; learn mixture weights by classifying the winning head | sample head by weight |
| Flow matching | `z^tau = (1-tau) eps + tau z_{t+1}`; `L = E || v(z^tau, tau; z_t, a_t) - (z_{t+1} - eps) ||^2`, `eps ~ N(0,I)`, `tau ~ U[0,1]` | Euler, `n_steps in {1, 2, 4, 8}` |

Parameter counts matched within 10% across heads (report them). Also train/evaluate the original
pretrained LeWM predictor as a reference row.

Rollout: autoregressive in latent space for horizon `H`; `S` samples per candidate.

## 4. Planner

CEM over action sequences `a_{1:H}`; keep the LeWM defaults for population, elites, iterations
unless Phase 0 timing forces a change (log it).

Costs per candidate `a`, from `S` sampled futures, `c^(s)(a) = || z_H^(s) - z_g ||^2`:
- mean: `(1/S) sum_s c^(s)`
- mean+std: `mean + beta * std`, `beta in {0.5, 1, 2}`
- CVaR_alpha: Rockafellar-Uryasev `min_eta eta + (1/alpha) E[(c - eta)_+]`; empirical estimator =
  mean of the `ceil(alpha * S)` largest samples. `alpha = 1` gives the mean.

Common random numbers: within one CEM iteration, every candidate uses the same noise
`eps^(1:S)` (and the same head indices for the mixture). Resample between iterations.
Edge case: with `S = 8, alpha = 0.1`, `ceil(0.8) = 1`, so CVaR is the max. Report that.

## 5. Metrics (definitions are binding)

Per evaluation cell = (env, p, head, cost, alpha/beta, S). Each cell has N episodes = 100 eval pairs
x 1 seed (seed 0; N = 100; the reference row has eval seeds 0 and 1, N = 200), each logged as one JSON
line (schema in the `report-results` skill), with its `seed` and `pair`. Protocol: `docs/decisions.md`
2026-11-14 "Main-grid eval protocol"; one seed since 2026-11-29 "Replan to Dec 10".

- **Resampling unit = the eval pair.** The episodes of one pair (all its seeds) share a start and goal,
  so they are not independent. With one seed per pair this is the ordinary bootstrap over episodes; the
  same code handles the reference row's 2 seeds per pair. Every CI below is a percentile bootstrap over **pairs**: draw the 100
  pairs with replacement, keep all episodes of each drawn pair together, recompute the statistic
  (10,000 resamples, fixed seed). (Approved by Rohan 2026-11-14.)
- **Success rate** = mean of the env's own success flag over the cell's episodes. 95% CI by the
  pair bootstrap. A Wilson interval (which treats episodes as independent) is shown only as a
  labeled reference, never as the CI.
- **Comparisons** (head vs head, cost vs cost, p vs p) are paired: per pair, d_i = (mean over the
  pair's episodes in cell A) - (same in cell B), using the same pairs and seeds; report mean d with
  a 95% CI from bootstrapping the d_i over pairs.
- **Worst-10% final cost** = mean of the top `ceil(0.1 N)` final costs in the cell (tail metric).
  Pair-bootstrap CI.
- **Failure rate** = 1 - success rate (reported separately because the hypotheses are about tails).
- **Plan time** = mean wall-clock seconds per replanning call (GPU, after warm-up).
- **Realized kick rate** (PushT; reported next to nominal `p` in every table and figure, and in the
  spread study). Each episode logs `n_steps`, `kicks_fired` (steps with `u_t < p`) and `kicks_full`
  (kicks applied at full size, `s = 1`). Per cell:
  `fired_rate = sum(kicks_fired) / sum(n_steps)`, which should match `p` (the `u_t` are i.i.d. and
  independent of the policy), and `full_rate = sum(kicks_full) / sum(n_steps)`, with a 95% CI by
  the pair bootstrap. `full_rate` depends on the policy: kicks into the agent or a wall are
  scaled back or vetoed (about 0.56 p in contact-heavy play, `docs/decisions.md` 2026-11-12).
  **Comparable across heads:** within each group of cells that differ only in the head, the heads'
  `full_rate` CIs must overlap. If they don't, the heads faced different realized noise, and that
  comparison is reported with this confound named (`aggregate.py` writes `kick_check.md`).
- **Calibration** (from fixed states and action sequences; 32 true simulator rollouts vs S predicted):
  - Energy score in latent space: `ES = (1/S) sum_s ||X_s - y|| - (1/(2 S^2)) sum_{s,s'} ||X_s - X_s'||`,
    averaged over true outcomes `y`. Lower is better.
  - Coverage of the central 80% predicted cost interval by realized costs (target 0.8).
  - Spearman correlation between predicted cost std and realized cost std across (state, plan) pairs.

## 6. Hypotheses

- **H1**: stochastic heads match the deterministic head at `p = 0` and pull ahead as `p` grows.
- **H2**: for a fixed head, CVaR lowers worst-10% cost and failure rate at a small cost in mean success.
- **H3**: predicted spread tracks realized spread (coverage near nominal, positive Spearman).

Fallbacks: if the frozen encoder misses outcome differences, fine-tune it with SIGReg; if CVaR
doesn't beat the mean cost, H3 still answers whether JEPA predictors capture dynamics uncertainty.

## 7. Experiment grid

**Current plan: results presented Thu Dec 3 (decision 2026-11-30 "Replan to Thu Dec 3").**
Last GPU results Wed Dec 2 evening; the budget (10 SU per week) is the binding constraint, so GPU work
runs off-peak in a few long chained jobs (`jobs/queue/main-s0.sh`, `main-s1.sh`, `main-s1-lite.sh`,
`ablate-p015.sh`). Priorities, in order:
1. Seed-0 main grid: 3 heads x {mean, mean+std (beta = 1), CVaR_0.25} x p in {0, 0.05, 0.15}, pairs
   100-199, S = 8, n_euler = 4 (det once, reported in all three columns), plus the reference row.
2. H3 calibration on the CPU worker (section 5; `cvar/calibration/`).
3. Seed-1 main grid, same protocol (fallback: p in {0, 0.15} only).
4. A small flow ablation at p = 0.15, seed 0: n_euler = 1 with mean and CVaR_0.25 (Proposition 2: should
   behave like det), and CVaR alpha in {0.1, 0.5}.
Cut: TwoRoom, the drag/mass conditions, the S and beta sweeps, the compute-matched control.
Heads: <= 40 epochs, early stopping (patience 3) on val, best-val weights (decisions 2026-11-30).

**Superseded: plan to the Dec 10 report (decision 2026-11-29 "Replan to Dec 10").**

Core (PushT, `randomize_physics` off): 3 heads x {mean, mean+std(beta=1), CVaR(alpha=0.25)} x
p in {0, 0.05, 0.15}, **seed 0** (training seed 0 = eval seed 0), our pairs 100-199 (100 episodes per
cell), S = 8 samples per candidate, flow n_euler = 4. The deterministic head (S = 1) gives identical plans under
all three costs: it runs once and is reported in all three columns. Plus the pretrained-LeWM
reference row (pairs 100-199, eval seeds 0 and 1) and the H3 calibration study (CPU worker).
Protocol: `docs/decisions.md` 2026-11-14 "Main-grid eval protocol".

Optional if time: flow head at p = 0.15, n_euler = 1, all three costs (compared with the main grid's
n_euler = 4 cells, same pairs and seed).

Cut: TwoRoom; the `randomize_physics` condition (drag and mass); the beta sweep; the S sweep; the
compute-matched control; seed 1; the separate training-timing job (the first training job, seed 0, all
three heads at p = 0.15, logs per-step time and is the measurement). Not planned (neither kept nor
cut): alpha in {0.1, 0.5}, n_euler in {2, 8}.

## 8. Compute budget

Proposal estimate: about 18 GPU-h training + 40 GPU-h evaluation (estimate, not measured).
DSMLP default: 10 SU per member per week per workspace (confirm on the Dashboard). The ECE 285
workspace grants only the `medium` class: 1 SU per GPU-hour peak, 0.5 off-peak (1 AM-4 PM Pacific).
So 10 SU buys 20 GPU-h a week off-peak or 10 at peak. The 40-60 GPU-h estimate costs 20-30 SU
off-peak (2-3 weeks of budget) or 40-60 SU at peak (most of the six weeks' 60 SU). Submit off-peak.
Plan:
- The CPU worker pod (free) for data collection and smoke tests; the laptop for aggregation and plotting.
- GPU only for latent pre-encoding, head training if it doesn't fit CPU, and planning evals.
- Measure seconds per episode in the Phase 0 smoke job, then size every eval job from that number.
- Pack several eval cells into one job (one pod start, one CUDA warm-up) when each cell is short.
- Keep the running total in `docs/gpu-ledger.md`.

## 9. Schedule (re-planned 2026-11-30 to a presentation on Thu Dec 3)

| When | What |
|---|---|
| Mon Nov 30 | First training job (det/mix/flow at p0.15, seed 0): done. Reference row (A5000). Jobs + submit_at.sh + H3 code; H3 ground truth starts on the worker |
| Tue Dec 1, 01:05 | `main-s0` (off-peak): flow p0.15 rerun + 6 heads at p0, p0.05, then the seed-0 grid |
| Tue Dec 1, morning | Check the budget: `main-s1` or `main-s1-lite`, then `ablate-p015`, off-peak; H3 scores as weights appear |
| Wed Dec 2, evening | Last GPU results; report-results on everything |
| Thu Dec 3 | Slides; presentation at night |

### Superseded: schedule of 2026-11-29 (final report Thu Dec 10)

UCSD's quarter ends Sat Dec 12 (finals Dec 5-12). **Plan for a final report on Thu Dec 10** until
Rohan confirms the date. SU weeks run Mon 00:00 to Mon 00:00 Pacific with no carry-over; off-peak
is 1 AM-4 PM Pacific. SU per item: `results/phase0/su_plan.md`.

| Week | Dates | Deliverable |
|---|---|---|
| A-B | Nov 9-22 | Phase 0 (done): env audit, install, codebase map, stochastic PushT + tests, GPU smoke, kick size = medium, head design |
| C | Sun Nov 29 (SU expire at midnight) | GPU: eviction test, then the pairs 50-99 replication check (CPU), then collect + encode, then the reference row. CPU: head code + training job (CPU smoke + resume test), the three costs with CRN, pair bootstrap in aggregate.py and the verifier |
| D | Nov 30-Dec 6 | Train seed 0: first job = 3 heads at p = 0.15 (training-time measurement), then p = 0, 0.05; main grid seed 0; H3 calibration (CPU) |
| E | Dec 7-9 | Spill-over only (the pessimistic week D is 13.1 SU, over 10); optional flow n_euler = 1; figures and report |
| | Thu Dec 10 | Final report |

Cut order if behind (**proposed by Claude 2026-11-29, awaiting Rohan**; from the top): the optional n_euler = 1 run, then the
mean+std column (mixture and flow), then p = 0.05. Never cut: p in {0, 0.15} with CIs, CVaR vs mean
on the flow head, the reference row, calibration (H3).
