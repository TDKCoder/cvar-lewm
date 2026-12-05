| env | p | kick | head | cost | alpha | beta | S | n_euler | n (pairs) | success % [95% CI, pair bootstrap] | Wilson (reference) | worst-10% cost [95% CI] | plan s | kicks/step: fired ; full [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pusht | 0.15 | medium | det | mean |  |  | 1 |  | 200 (100) | 44.5 [37.0, 52.5] | [37.8, 51.4] | 377.7 [352.7, 402.2] | 1.01 | 0.1510 ; 0.1250 [0.1159, 0.1342] |
| pusht | 0.15 | medium | flow | cvar | 0.25 |  | 8 | 4 | 200 (100) | 36.0 [29.0, 43.5] | [29.7, 42.9] | 391.2 [362.5, 418.2] | 6.25 | 0.1534 ; 0.1283 [0.1196, 0.1369] |
| pusht | 0.15 | medium | flow | mean |  |  | 8 | 4 | 200 (100) | 42.0 [35.0, 49.5] | [35.4, 48.9] | 392.9 [366.6, 412.3] | 6.25 | 0.1521 ; 0.1268 [0.1178, 0.1359] |
| pusht | 0.15 | medium | flow | mean+std |  | 1 | 8 | 4 | 200 (100) | 38.0 [31.0, 45.5] | [31.6, 44.9] | 391.1 [363.7, 413.7] | 6.25 | 0.1502 ; 0.1253 [0.1167, 0.1339] |
| pusht | 0.15 | medium | mix | cvar | 0.25 |  | 8 |  | 200 (100) | 40.5 [33.0, 48.5] | [33.9, 47.4] | 374.9 [353.1, 395.9] | 5.74 | 0.1506 ; 0.1216 [0.1128, 0.1306] |
| pusht | 0.15 | medium | mix | mean |  |  | 8 |  | 200 (100) | 46.0 [38.0, 54.0] | [39.2, 52.9] | 383.9 [355.8, 405] | 5.74 | 0.1517 ; 0.1248 [0.1159, 0.1336] |
| pusht | 0.15 | medium | mix | mean+std |  | 1 | 8 |  | 200 (100) | 41.5 [34.0, 49.0] | [34.9, 48.4] | 377.8 [352.5, 399.5] | 5.74 | 0.1516 ; 0.1249 [0.1162, 0.1337] |

CIs: 95% percentile bootstrap over eval pairs (all episodes of a pair resampled together), 10,000 resamples. Wilson treats episodes as independent; shown for reference only.
