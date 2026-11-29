| env | p | kick | head | cost | alpha | beta | S | n_euler | n (pairs) | success % [95% CI, pair bootstrap] | Wilson (reference) | worst-10% cost [95% CI] | plan s | kicks/step: fired ; full [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pusht | 0 |  | lewm-pretrained | mean |  |  |  |  | 50 (50) | 84.0 [74.0, 94.0] | [71.5, 91.7] | 226.7 [98.65, 329.8] | 1.11 | 0.0000 ; 0.0000 [0.0000, 0.0000] |
| pusht | 0.05 | large | lewm-pretrained | mean |  |  |  |  | 50 (50) | 48.0 [34.0, 62.0] | [34.8, 61.5] | 369.4 [311.3, 401.5] | 1.1 | 0.0466 ; 0.0302 [0.0223, 0.0384] |
| pusht | 0.05 | medium | lewm-pretrained | mean |  |  |  |  | 50 (50) | 78.0 [66.0, 88.0] | [64.8, 87.2] | 314.9 [207.2, 378.4] | 1.1 | 0.0462 ; 0.0316 [0.0233, 0.0407] |
| pusht | 0.15 | large | lewm-pretrained | mean |  |  |  |  | 50 (50) | 26.0 [14.0, 38.0] | [15.9, 39.6] | 404.3 [383.4, 414] | 1.11 | 0.1540 ; 0.1126 [0.0968, 0.1279] |
| pusht | 0.15 | medium | lewm-pretrained | mean |  |  |  |  | 50 (50) | 42.0 [28.0, 56.0] | [29.4, 55.8] | 381.6 [329.8, 413.2] | 1.1 | 0.1538 ; 0.1220 [0.1057, 0.1384] |

CIs: 95% percentile bootstrap over eval pairs (all episodes of a pair resampled together), 10,000 resamples. Wilson treats episodes as independent; shown for reference only.
