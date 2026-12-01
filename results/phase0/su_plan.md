# SU plan to the Dec 10 report, weeks C-E (A5000 timings from the first training job (train-p0.15-s0-es); plan calls per episode from the A30 kick check)

A5000 planning-shaped rollouts (N = 300 x S, 5 steps, no encoding): det 0.0196 s (S = 1), mix 0.1012 s (S = 8), flow 0.1095 s (S = 8, 4 Euler steps) -> a5 = 0.0079, b5 = 0.0117 s per trunk pass, velocity MLP f = 0.022 of a trunk pass. Plus 0.0161 s per get_cost for encoding goal + start (the A30 fit's intercept, an upper bound). For comparison the A30 fit: get_cost(P) = 0.0161 + 0.0248 P (P = 8: 0.214 s; A5000 model: 0.117 s). The eval jobs must then run on an A5000 (CVL_GPU=a5000).
Training, measured per epoch (wall time incl. validation / epochs run, 3,255 steps): det 50 s, mix 53 s, flow 66 s. Expected epochs: det 5, mix 9 (as at p0.15), flow 40 (the cap); pessimistic 40 for every head.

get_cost(P) = 0.0241 + 0.0117 P s (A5000 model above). Plan call = 30 x get_cost(P). Plan calls per episode (kick check, pretrained LeWM): c = 1.28 / 1.34 / 1.54 at p = 0 / 0.05 / 0.15 (medium); non-planning time e = 0.140 s per episode.
P = trunk passes per candidate: deterministic 1; mixture S; flow S x (1 + 0.022 x 4 Euler steps) = 1.09 S (the velocity MLP costs f = 0.022 of a trunk pass: measured on the A5000).
One (head, cost) run of the main grid = 3 p x 1 seed (seed 0) x 100 pairs = 300 episodes. GPU-h below are before the 1.25x buffer.

## Main grid per method, GPU-h per (head, cost) run

| head | cost | S = 4: P | GPU-h | S = 8: P | GPU-h | S = 16: P | GPU-h | S = 8, c = 2 |
|---|---|---|---|---|---|---|---|---|
| deterministic | mean | 1 | 0.14 | 1 | 0.14 | 1 | 0.14 | 0.19 |
| deterministic | mean+std | same plans as mean (S = 1): run once, reported in all three columns | | | | | | |
| deterministic | CVaR_0.25 | same plans as mean (S = 1): run once, reported in all three columns | | | | | | |
| mixture | mean | 4 | 0.26 | 8 | 0.42 | 16 | 0.74 | 0.60 |
| mixture | mean+std | 4 | 0.26 | 8 | 0.42 | 16 | 0.74 | 0.60 |
| mixture | CVaR_0.25 | 4 | 0.26 | 8 | 0.42 | 16 | 0.74 | 0.60 |
| flow | mean | 4.36 | 0.27 | 8.71 | 0.45 | 17.4 | 0.80 | 0.64 |
| flow | mean+std | 4.36 | 0.27 | 8.71 | 0.45 | 17.4 | 0.80 | 0.64 |
| flow | CVaR_0.25 | 4.36 | 0.27 | 8.71 | 0.45 | 17.4 | 0.80 | 0.64 |

| S | grid GPU-h (7 runs, seed 0) | SU off-peak (x1.25, 2 jobs) | pessimistic (c = 2) SU |
|---|---|---|---|
| 4 | 1.7 | 1.2 | 1.6 |
| 8 (main grid) | 2.7 | 1.8 | 2.5 |
| 16 | 4.8 | 3.1 | 4.4 |

Edge case: at S = 4, CVaR_0.25 is the max of 4 samples (ceil(0.25 x 4) = 1); at S = 8 it is the mean of the 2 largest. Hence S = 8. (The S sweep is cut; the rows for S = 4 and 16 are for reference.)

## Week-by-week (10 SU per week, Mon 00:00-Mon 00:00 Pacific, no carry-over; 12 h max per job)

| week | item | GPU-h | GPU-h pessimistic | jobs | SU off-peak | SU pessimistic |
|---|---|---|---|---|---|---|
| C | eviction test (pairs 50-99 kick check, killed + resumed) | 0.14 | 0.28 | 2 | 0.18 | 0.27 |
| C | collect + encode, 3 main-grid conditions | 0.31 | 0.53 | 1 | 0.24 | 0.38 |
| D | pretrained-LeWM reference row (600 ep: 3 p x eval seeds 0, 1; requeued, the Nov 29 submission left no run dir) | 0.27 | 0.38 | 1 | 0.22 | 0.29 |
| D | DONE: train seed 0, 3 heads at p = 0.15, 20-epoch cap (measured wall time, training only) | 0.57 | 0.57 | 1 | 0.40 | 0.40 |
| D | train flow p = 0.15 (rerun, cap 40) + 3 heads at p = 0, 0.05 (7 runs, one job) | 2.61 | 4.51 | 1 | 1.68 | 2.86 |
| D | main grid, seed 0 (7 runs x 300 ep, S = 8) | 2.73 | 3.91 | 2 | 1.80 | 2.54 |
| D | calibration study H3 (CPU worker: true rollouts + head samples) | 0.00 | 0.00 | 0 | 0.00 | 0.00 |
| E | OPTIONAL if time: flow n_euler = 1 at p = 0.15, 3 costs x 100 ep (n = 4 from the main grid) | 0.47 | 0.61 | 1 | 0.34 | 0.43 |

| week | dates | SU off-peak | pessimistic | of 10 |
|---|---|---|---|---|
| C | Nov 23-29 (expires Mon Nov 30 00:00) | 0.4 | 0.6 | ok |
| D | Nov 30-Dec 6 | 4.1 | 6.1 | ok |
| E | Dec 7-9 (report Thu Dec 10) | 0.3 | 0.4 | ok |

Core plan (weeks C-D, without the optional item): 4.5 SU expected, 6.7 pessimistic.
Cut (decision 2026-11-29): TwoRoom, randomize_physics (drag and mass), beta sweep, S sweep,
the compute-matched control, seed 1, the separate training-timing job. Not planned (neither kept nor
cut; open): alpha in {0.1, 0.5}, Euler n in {2, 8}.
Per-run training estimate (A5000, measured per epoch): det 0.07, mix 0.13, flow 0.73 GPU-h; 40 epochs: det 0.56, mix 0.59. SU already spent (incl. the stopped and stuck submissions) is in docs/gpu-ledger.md; this table is the plan, not the spend.
Longest single job: main grid flow runs of one seed = 1.9 GPU-h pessimistic (limit 12 h).
Caveats: the A5000 model is fit through P = 1 and 8 (flow at S = 8 is P = 8.7, measured directly); get_cost on an A30 takes ~1.8x longer at S = 8 (1.15x for det; A30 fit); c comes from the pretrained head (a weaker head succeeds less often, so c -> 2: the pessimistic column).

## Dec 3 plan: the queued jobs (A5000, off-peak, x1.25 buffer)

Expected = det/mix epochs as at p0.15, flow to the 40-epoch cap, plan calls per episode as the pretrained head; pessimistic = every head 40 epochs, 2 plan calls per episode. Includes pod start + venv (5 min), data/model loads (2 min per training phase, 0.5 per eval phase) and rollout timing (1 min per trained run).

| job | GPU-h expected | GPU-h pessimistic | SU off-peak expected | SU off-peak pessimistic | SU if all at peak (pess.) |
|---|---|---|---|---|---|
| main-s0 | 5.71 | 8.78 | 3.57 | 5.49 | 10.97 |
| main-s1 | 5.94 | 9.96 | 3.72 | 6.23 | 12.45 |
| main-s1-lite | 4.02 | 6.67 | 2.51 | 4.17 | 8.33 |
| ablate-p015 | 0.73 | 0.92 | 0.46 | 0.57 | 1.15 |

| combination | SU off-peak: expected - pessimistic |
|---|---|
| main-s0 + main-s1 + ablate-p015 | 7.7 - 12.3 |
| main-s0 + main-s1-lite + ablate-p015 | 6.5 - 10.2 |

Already spent this week (Mon Nov 30 on; estimated from docs/gpu-ledger.md, the dashboard is down): 0.6 - 3.7 SU, so 6.3 - 9.4 SU are left of 10.
