# SU estimate, spec section 7 main grid (A30 timings)

get_cost(P) = 0.0161 + 0.0248 P s (fit to N = 300..4800, i.e. P = 1..16; max residual 0.0012 s). Plan call = 30 x get_cost. Plan calls per episode c = 1.484 (kick-check mean; max 2); non-planning time e = 0.140 s/episode. 600 episodes per (head, cost) cell. Flow: P = S x 4 Euler steps. Hours are GPU-h before the 1.25x buffer.

| head | cost | S | P = rollouts/candidate | plan call (s) | GPU-h per cell (c = 1.48) | GPU-h if c = 2 |
|---|---|---|---|---|---|---|
| deterministic | mean | 1 | 1 | 1.2 | 0.33 | 0.43 |
| deterministic | mean+std | 1 | 1 | 1.2 | 0.33 | 0.43 |
| deterministic | CVaR | 1 | 1 | 1.2 | 0.33 | 0.43 |
| mixture | mean | 4 | 4 | 3.5 | 0.88 | 1.18 |
| mixture | mean+std | 4 | 4 | 3.5 | 0.88 | 1.18 |
| mixture | CVaR | 4 | 4 | 3.5 | 0.88 | 1.18 |
| flow | mean | 4 | 16 | 12.4 | 3.09 | 4.15 |
| flow | mean+std | 4 | 16 | 12.4 | 3.09 | 4.15 |
| flow | CVaR | 4 | 16 | 12.4 | 3.09 | 4.15 |
| mixture | mean | 8 | 8 | 6.4 | 1.61 | 2.17 |
| mixture | mean+std | 8 | 8 | 6.4 | 1.61 | 2.17 |
| mixture | CVaR | 8 | 8 | 6.4 | 1.61 | 2.17 |
| flow | mean | 8 | 32 | 24.3 | 6.03 | 8.12 |
| flow | mean+std | 8 | 32 | 24.3 | 6.03 | 8.12 |
| flow | CVaR | 8 | 32 | 24.3 | 6.03 | 8.12 |
| mixture | mean | 16 | 16 | 12.4 | 3.09 | 4.15 |
| mixture | mean+std | 16 | 16 | 12.4 | 3.09 | 4.15 |
| mixture | CVaR | 16 | 16 | 12.4 | 3.09 | 4.15 |
| flow | mean | 16 | 64 | 48.1 | 11.92 | 16.05 |
| flow | mean+std | 16 | 64 | 48.1 | 11.92 | 16.05 |
| flow | CVaR | 16 | 64 | 48.1 | 11.92 | 16.05 |

Deterministic rows are the same for every S (S = 1). mean, mean+std and CVaR cost the same per S.

| S (mixture and flow) | grid GPU-h (c measured) | x1.25 + job overhead | SU off-peak | SU peak | GPU-h if c = 2 -> SU off-peak |
|---|---|---|---|---|---|
| 4 | 12.9 | 16.7 | 8.3 | 16.7 | 17.3 -> 11.1 |
| 8 | 23.9 | 30.5 | 15.2 | 30.5 | 32.2 -> 20.4 |
| 16 | 46.0 | 58.1 | 29.0 | 58.1 | 61.9 -> 39.0 |

Budget: 10 SU/week x 5 weeks left (B-F) = 50 SU (= 100 GPU-h off-peak or 50 at peak), shared with head training, data encoding, ablations and TwoRoom.
Caveats: P > 16 extrapolates the fit beyond the measured range (flow S = 8 and 16); the flow head's velocity-net cost per pass is assumed equal to LeWM's predictor; c comes from the pretrained head on the kick-check conditions (a weaker head succeeds less, so c -> 2).
