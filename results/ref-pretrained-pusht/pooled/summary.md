| env | p | kick | head | cost | alpha | beta | S | n_euler | n (pairs) | success % [95% CI, pair bootstrap] | Wilson (reference) | worst-10% cost [95% CI] | plan s | kicks/step: fired ; full [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pusht | 0 |  | lewm-pretrained | mean |  |  |  |  | 200 (100) | 86.0 [79.5, 92.0] | [80.5, 90.1] | 123.5 [67.84, 205.2] | 1.02 | 0.0000 ; 0.0000 [0.0000, 0.0000] |
| pusht | 0.05 | medium | lewm-pretrained | mean |  |  |  |  | 200 (100) | 74.0 [67.0, 81.0] | [67.5, 79.6] | 262.5 [193.6, 323.8] | 1.02 | 0.0483 ; 0.0371 [0.0318, 0.0425] |
| pusht | 0.15 | medium | lewm-pretrained | mean |  |  |  |  | 200 (100) | 47.0 [39.5, 54.5] | [40.2, 53.9] | 403.3 [352.1, 441.4] | 1.02 | 0.1482 ; 0.1203 [0.1112, 0.1291] |

CIs: 95% percentile bootstrap over eval pairs (all episodes of a pair resampled together), 10,000 resamples. Wilson treats episodes as independent; shown for reference only.
