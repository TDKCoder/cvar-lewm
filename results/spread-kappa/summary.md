| env | p | kick | head | cost | alpha | beta | S | n_euler | n (pairs) | success % [95% CI, pair bootstrap] | Wilson (reference) | worst-10% cost [95% CI] | plan s | kicks/step: fired ; full [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pusht | 0.15 | medium | flow | cvar | 0.25 |  | 8 | 4 | 100 (100) | 24.0 [16.0, 33.0] | [16.7, 33.2] | 398.2 [349, 429.4] | 6.26 | 0.1474 ; 0.1243 [0.1133, 0.1354] |
| pusht | 0.15 | medium | flow | mean |  |  | 8 | 4 | 100 (100) | 33.0 [24.0, 42.0] | [24.6, 42.7] | 424.8 [366.9, 452.6] | 6.27 | 0.1470 ; 0.1232 [0.1114, 0.1345] |
| pusht | 0.15 | medium | mix | cvar | 0.25 |  | 8 |  | 100 (100) | 31.0 [22.0, 40.0] | [22.8, 40.6] | 371.9 [328.1, 411.9] | 5.76 | 0.1465 ; 0.1172 [0.1056, 0.1288] |
| pusht | 0.15 | medium | mix | mean |  |  | 8 |  | 100 (100) | 52.0 [42.0, 62.0] | [42.3, 61.5] | 367.2 [300.9, 424.8] | 5.76 | 0.1481 ; 0.1200 [0.1078, 0.1320] |

CIs: 95% percentile bootstrap over eval pairs (all episodes of a pair resampled together), 10,000 resamples. Wilson treats episodes as independent; shown for reference only.
