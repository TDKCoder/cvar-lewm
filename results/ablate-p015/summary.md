| env | p | kick | head | cost | alpha | beta | S | n_euler | n (pairs) | success % [95% CI, pair bootstrap] | Wilson (reference) | worst-10% cost [95% CI] | plan s | kicks/step: fired ; full [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pusht | 0.15 | medium | flow | cvar | 0.25 |  | 32 | 4 | 100 (100) | 35.0 [26.0, 45.0] | [26.4, 44.7] | 405.6 [356.3, 437] | 24.5 | 0.1490 ; 0.1264 [0.1153, 0.1373] |
| pusht | 0.15 | medium | flow | cvar | 0.25 |  | 8 | 1 | 100 (100) | 34.0 [25.0, 44.0] | [25.5, 43.7] | 420.5 [369.1, 445.7] | 6.01 | 0.1471 ; 0.1239 [0.1137, 0.1341] |
| pusht | 0.15 | medium | flow | cvar | 0.5 |  | 8 | 4 | 100 (100) | 33.0 [24.0, 43.0] | [24.6, 42.7] | 408.6 [347.4, 443.4] | 6.42 | 0.1475 ; 0.1220 [0.1112, 0.1323] |
| pusht | 0.15 | medium | flow | mean |  |  | 8 | 1 | 100 (100) | 35.0 [26.0, 44.0] | [26.4, 44.7] | 402.1 [353.3, 436.3] | 6.01 | 0.1460 ; 0.1215 [0.1108, 0.1320] |
| pusht | 0.15 | medium | mix | cvar | 0.25 |  | 32 |  | 100 (100) | 44.0 [34.0, 54.0] | [34.7, 53.8] | 353.4 [306.1, 388.6] | 22.6 | 0.1504 ; 0.1207 [0.1085, 0.1325] |

CIs: 95% percentile bootstrap over eval pairs (all episodes of a pair resampled together), 10,000 resamples. Wilson treats episodes as independent; shown for reference only.
