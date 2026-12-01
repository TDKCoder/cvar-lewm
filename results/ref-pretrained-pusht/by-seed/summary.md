| env | p | kick | head | cost | alpha | beta | S | n_euler | seed | n (pairs) | success % [95% CI, pair bootstrap] | Wilson (reference) | worst-10% cost [95% CI] | plan s | kicks/step: fired ; full [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pusht | 0 |  | lewm-pretrained | mean |  |  |  |  | 0 | 100 (100) | 86.0 [79.0, 92.0] | [77.9, 91.5] | 131.2 [62.81, 227.3] | 1.03 | 0.0000 ; 0.0000 [0.0000, 0.0000] |
| pusht | 0 |  | lewm-pretrained | mean |  |  |  |  | 1 | 100 (100) | 86.0 [79.0, 92.0] | [77.9, 91.5] | 115.7 [66.95, 181.2] | 1.02 | 0.0000 ; 0.0000 [0.0000, 0.0000] |
| pusht | 0.05 | medium | lewm-pretrained | mean |  |  |  |  | 0 | 100 (100) | 74.0 [65.0, 82.0] | [64.6, 81.6] | 251.2 [168.7, 328.4] | 1.02 | 0.0467 ; 0.0363 [0.0299, 0.0433] |
| pusht | 0.05 | medium | lewm-pretrained | mean |  |  |  |  | 1 | 100 (100) | 74.0 [65.0, 82.0] | [64.6, 81.6] | 273.8 [175.8, 354.9] | 1.02 | 0.0499 ; 0.0379 [0.0313, 0.0446] |
| pusht | 0.15 | medium | lewm-pretrained | mean |  |  |  |  | 0 | 100 (100) | 45.0 [35.0, 55.0] | [35.6, 54.8] | 422.8 [362, 464.4] | 1.02 | 0.1453 ; 0.1193 [0.1077, 0.1308] |
| pusht | 0.15 | medium | lewm-pretrained | mean |  |  |  |  | 1 | 100 (100) | 49.0 [39.0, 59.0] | [39.4, 58.7] | 379 [306.4, 422.6] | 1.02 | 0.1512 ; 0.1213 [0.1103, 0.1321] |

CIs: 95% percentile bootstrap over eval pairs (all episodes of a pair resampled together), 10,000 resamples. Wilson treats episodes as independent; shown for reference only.
