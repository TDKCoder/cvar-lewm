| env | p | kick | head | cost | alpha | beta | S | n_euler | n (pairs) | success % [95% CI, pair bootstrap] | Wilson (reference) | worst-10% cost [95% CI] | plan s | kicks/step: fired ; full [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pusht | 0 |  | lewm-pretrained | mean |  |  |  |  | 100 (100) | 86.0 [79.0, 92.0] | [77.9, 91.5] | 131.2 [63.65, 229] | 1.03 | 0.0000 ; 0.0000 [0.0000, 0.0000] |
| pusht | 0.05 | medium | lewm-pretrained | mean |  |  |  |  | 100 (100) | 74.0 [65.0, 82.0] | [64.6, 81.6] | 251.2 [168.7, 328.6] | 1.02 | 0.0467 ; 0.0363 [0.0297, 0.0432] |
| pusht | 0.15 | medium | lewm-pretrained | mean |  |  |  |  | 100 (100) | 45.0 [35.0, 55.0] | [35.6, 54.8] | 422.8 [362.9, 464.1] | 1.02 | 0.1453 ; 0.1193 [0.1075, 0.1308] |

CIs: 95% percentile bootstrap over eval pairs (all episodes of a pair resampled together), 10,000 resamples. Wilson treats episodes as independent; shown for reference only.
