# SU plan to the Dec 10 report, weeks C-E (A30 timings from smoke-eval-pusht)

get_cost(P) = 0.0161 + 0.0248 P s (fit to P = 1..16; max residual 0.0012 s). Plan call = 30 x get_cost(P). Plan calls per episode (kick check, pretrained LeWM): c = 1.28 / 1.34 / 1.54 at p = 0 / 0.05 / 0.15 (medium); non-planning time e = 0.140 s per episode.
P = trunk passes per candidate: deterministic 1; mixture S; flow S x (1 + 0.1 x 4 Euler steps) = 1.4 S (the velocity MLP is assumed to cost 0.1 of a trunk pass; re-time once the head exists).
One (head, cost) run of the main grid = 3 p x 1 seed (seed 0) x 100 pairs = 300 episodes. GPU-h below are before the 1.25x buffer.

## Main grid per method, GPU-h per (head, cost) run

| head | cost | S = 4: P | GPU-h | S = 8: P | GPU-h | S = 16: P | GPU-h | S = 8, c = 2 |
|---|---|---|---|---|---|---|---|---|
| deterministic | mean | 1 | 0.15 | 1 | 0.15 | 1 | 0.15 | 0.22 |
| deterministic | mean+std | same plans as mean (S = 1): run once, reported in all three columns | | | | | | |
| deterministic | CVaR_0.25 | same plans as mean (S = 1): run once, reported in all three columns | | | | | | |
| mixture | mean | 4 | 0.41 | 8 | 0.76 | 16 | 1.44 | 1.08 |
| mixture | mean+std | 4 | 0.41 | 8 | 0.76 | 16 | 1.44 | 1.08 |
| mixture | CVaR_0.25 | 4 | 0.41 | 8 | 0.76 | 16 | 1.44 | 1.08 |
| flow | mean | 5.6 | 0.55 | 11.2 | 1.03 | 22.4 | 1.99 | 1.48 |
| flow | mean+std | 5.6 | 0.55 | 11.2 | 1.03 | 22.4 | 1.99 | 1.48 |
| flow | CVaR_0.25 | 5.6 | 0.55 | 11.2 | 1.03 | 22.4 | 1.99 | 1.48 |

| S | grid GPU-h (7 runs, seed 0) | SU off-peak (x1.25, 2 jobs) | pessimistic (c = 2) SU |
|---|---|---|---|
| 4 | 3.0 | 2.0 | 2.8 |
| 8 (main grid) | 5.5 | 3.5 | 5.0 |
| 16 | 10.5 | 6.6 | 9.5 |

Edge case: at S = 4, CVaR_0.25 is the max of 4 samples (ceil(0.25 x 4) = 1); at S = 8 it is the mean of the 2 largest. Hence S = 8. (The S sweep is cut; the rows for S = 4 and 16 are for reference.)

## Week-by-week (10 SU per week, Mon 00:00-Mon 00:00 Pacific, no carry-over; 12 h max per job)

| week | item | GPU-h | GPU-h pessimistic | jobs | SU off-peak | SU pessimistic |
|---|---|---|---|---|---|---|
| C | eviction test (pairs 50-99 kick check, killed + resumed) | 0.14 | 0.28 | 2 | 0.18 | 0.27 |
| C | collect + encode, 3 main-grid conditions | 0.31 | 0.53 | 1 | 0.24 | 0.38 |
| C | pretrained-LeWM reference row (600 ep: 3 p x eval seeds 0, 1) | 0.31 | 0.43 | 1 | 0.24 | 0.32 |
| D | train seed 0, 3 heads at p = 0.15 (3 runs; logs per-step time = the training-time measurement) | 2.11 | 4.22 | 1 | 1.37 | 2.69 |
| D | train seed 0, 3 heads at p = 0, 0.05 (6 runs; re-sized from the first job's timing) | 4.22 | 8.45 | 2 | 2.73 | 5.37 |
| D | main grid, seed 0 (7 runs x 300 ep, S = 8) | 5.51 | 7.91 | 2 | 3.54 | 5.04 |
| D | calibration study H3 (CPU worker: true rollouts + head samples) | 0.00 | 0.00 | 0 | 0.00 | 0.00 |
| E | OPTIONAL if time: flow n_euler = 1 at p = 0.15, 3 costs x 100 ep (n = 4 from the main grid) | 0.91 | 1.18 | 1 | 0.62 | 0.79 |

| week | dates | SU off-peak | pessimistic | of 10 |
|---|---|---|---|---|
| C | Nov 23-29 (expires Mon Nov 30 00:00) | 0.7 | 1.0 | ok |
| D | Nov 30-Dec 6 | 7.6 | 13.1 | over |
| E | Dec 7-9 (report Thu Dec 10) | 0.6 | 0.8 | ok |

Core plan (weeks C-D, without the optional item): 8.3 SU expected, 14.1 pessimistic.
Cut (decision 2026-11-29): TwoRoom, randomize_physics (drag and mass), beta sweep, S sweep,
the compute-matched control, seed 1, the separate training-timing job. Not planned (neither kept nor
cut; open): alpha in {0.1, 0.5}, Euler n in {2, 8}.
Per-run training estimate: 0.68 GPU-h (det/mixture), 0.75 (flow) on one condition (494,462 windows x 100 epochs at 50 us per window): an extrapolation from inference timings, not a measurement.
Longest single job: main grid flow runs of one seed = 4.4 GPU-h pessimistic (limit 12 h).
Caveats: P > 16 extrapolates the get_cost fit; c comes from the pretrained head (a weaker head succeeds less often, so c -> 2: the pessimistic column).
