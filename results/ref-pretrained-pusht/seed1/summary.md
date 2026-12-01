| env | p | kick | head | cost | alpha | beta | S | n_euler | n (pairs) | success % [95% CI, pair bootstrap] | Wilson (reference) | worst-10% cost [95% CI] | plan s | kicks/step: fired ; full [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pusht | 0 |  | lewm-pretrained | mean |  |  |  |  | 100 (100) | 86.0 [79.0, 92.0] | [77.9, 91.5] | 115.7 [68.34, 180.3] | 1.02 | 0.0000 ; 0.0000 [0.0000, 0.0000] |
| pusht | 0.05 | medium | lewm-pretrained | mean |  |  |  |  | 100 (100) | 74.0 [65.0, 82.0] | [64.6, 81.6] | 273.8 [176.4, 357.5] | 1.02 | 0.0499 ; 0.0379 [0.0313, 0.0447] |
| pusht | 0.15 | medium | lewm-pretrained | mean |  |  |  |  | 100 (100) | 49.0 [39.0, 59.0] | [39.4, 58.7] | 379 [307.2, 423.3] | 1.02 | 0.1512 ; 0.1213 [0.1100, 0.1319] |

CIs: 95% percentile bootstrap over eval pairs (all episodes of a pair resampled together), 10,000 resamples. Wilson treats episodes as independent; shown for reference only.
