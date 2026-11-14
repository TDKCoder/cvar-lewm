# SU plan, weeks B-F (A30 timings from smoke-eval-pusht)

get_cost(P) = 0.0161 + 0.0248 P s (fit to P = 1..16; max residual 0.0012 s). Plan call = 30 x get_cost(P). Plan calls per episode (kick check, pretrained LeWM): c = 1.28 / 1.34 / 1.54 at p = 0 / 0.05 / 0.15 (medium); non-planning time e = 0.140 s per episode.
P = trunk passes per candidate: deterministic 1; mixture S; flow S x (1 + 0.1 x 4 Euler steps) = 1.4 S (the velocity MLP is assumed to cost 0.1 of a trunk pass; re-time once the head exists).
One (head, cost) run of the main grid = 3 p x 2 seeds x 100 pairs = 600 episodes. GPU-h below are before the 1.25x buffer.

## Main grid per method, GPU-h per (head, cost) run

| head | cost | S = 4: P | GPU-h | S = 8: P | GPU-h | S = 16: P | GPU-h | S = 8, c = 2 |
|---|---|---|---|---|---|---|---|---|
| deterministic | mean | 1 | 0.31 | 1 | 0.31 | 1 | 0.31 | 0.43 |
| deterministic | mean+std | same plans as mean (S = 1): run once, reported in all three columns | | | | | | |
| deterministic | CVaR_0.25 | same plans as mean (S = 1): run once, reported in all three columns | | | | | | |
| mixture | mean | 4 | 0.82 | 8 | 1.51 | 16 | 2.89 | 2.17 |
| mixture | mean+std | 4 | 0.82 | 8 | 1.51 | 16 | 2.89 | 2.17 |
| mixture | CVaR_0.25 | 4 | 0.82 | 8 | 1.51 | 16 | 2.89 | 2.17 |
| flow | mean | 5.6 | 1.10 | 11.2 | 2.06 | 22.4 | 3.99 | 2.96 |
| flow | mean+std | 5.6 | 1.10 | 11.2 | 2.06 | 22.4 | 3.99 | 2.96 |
| flow | CVaR_0.25 | 5.6 | 1.10 | 11.2 | 2.06 | 22.4 | 3.99 | 2.96 |

| S | grid GPU-h (7 runs) | SU off-peak (x1.25, 2 jobs) | pessimistic (c = 2) SU |
|---|---|---|---|
| 4 | 6.1 | 3.9 | 5.5 |
| 8 (main grid) | 11.0 | 7.0 | 10.0 |
| 16 | 20.9 | 13.2 | 18.9 |

Edge case: at S = 4, CVaR_0.25 is the max of 4 samples (ceil(0.25 x 4) = 1); at S = 8 it is the mean of the 2 largest. Hence S = 8.

## Week-by-week (10 SU per week, Mon 00:00-Mon 00:00 Pacific, no carry-over; 12 h max per job)

| week | item | GPU-h | GPU-h pessimistic | jobs | SU off-peak | SU pessimistic |
|---|---|---|---|---|---|---|
| A | eviction test (pairs 50-99 kick check, killed + resumed) | 0.14 | 0.28 | 2 | 0.18 | 0.27 |
| A | pretrained-LeWM reference row (600 ep, main-grid protocol) | 0.31 | 0.43 | 1 | 0.24 | 0.32 |
| B | collect + encode, 3 main-grid conditions (after the quota) | 0.31 | 0.53 | 1 | 0.24 | 0.38 |
| B | train 3 heads x 3 p, seed 0 (9 runs; the first job also times training and the real flow get_cost) | 6.33 | 12.67 | 3 | 4.10 | 8.06 |
| B | train 3 heads x 3 p, seed 1 (9 runs; slips to C if training is slower than estimated) | 6.33 | 12.67 | 3 | 4.10 | 8.06 |
| C | main grid, seed 0 (7 runs x 300 ep, S = 8) | 5.51 | 7.91 | 2 | 3.54 | 5.04 |
| C | main grid, seed 1 (7 runs x 300 ep, S = 8) | 5.51 | 7.91 | 2 | 3.54 | 5.04 |
| D | calibration study H3 (CPU worker: true rollouts + head samples) | 0.00 | 0.00 | 0 | 0.00 | 0.00 |
| D | ablations, flow at p = 0.15: alpha {0.1, 0.5}, S {4, 16}, Euler {1, 2, 8}, beta {0.5, 2} (9 x 200 ep) | 7.16 | 9.28 | 2 | 4.57 | 5.90 |
| D | randomize_physics: collect 2 conditions + train det, flow x 2 conditions x 2 seeds (8 runs) | 5.93 | 11.79 | 3 | 3.85 | 7.51 |
| E | randomize_physics eval: det + flow {mean, CVaR} x p {0, 0.15} x 2 seeds (1,200 ep) | 3.00 | 4.24 | 1 | 1.92 | 2.70 |
| E | TwoRoom: collect 2 conditions + train 3 heads x 2 conditions x 2 seeds (12 runs), PushT proxy | 8.65 | 17.24 | 3 | 5.55 | 10.92 |
| F | TwoRoom eval: det + mix/flow {mean, CVaR} + pretrained, slip off/on (2,400 ep), PushT proxy | 5.26 | 7.42 | 1 | 3.33 | 4.68 |

| week | dates | SU off-peak | pessimistic | of 10 |
|---|---|---|---|---|
| A | Nov 9-15 (expires Mon Nov 16 00:00) | 0.4 | 0.6 | ok |
| B | Nov 16-22 | 8.4 | 16.5 | over |
| C | Nov 23-29 | 7.1 | 10.1 | over |
| D | Nov 30-Dec 6 | 8.4 | 13.4 | over |
| E | Dec 7-13 | 7.5 | 13.6 | over |
| F | Dec 14-20 | 3.3 | 4.7 | ok |

Weeks B-F: 34.7 SU expected, 58.3 pessimistic, of 50.
Per-run training estimate: 0.68 GPU-h (det/mixture), 0.75 (flow) on one condition (494,462 windows x 100 epochs at 50 us per window): an extrapolation from inference timings, not a measurement.
Longest single job: main grid flow runs of one seed = 4.4 GPU-h pessimistic (limit 12 h).
Caveats: P > 16 extrapolates the get_cost fit; c comes from the pretrained head (a weaker head succeeds less often, so c -> 2: the pessimistic column); TwoRoom uses PushT numbers as a proxy.
