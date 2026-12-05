# all pairs (100-199 + 300-399), seeds 0+1: cells

| head | score | pairs | episodes | success % [CI] | worst-10% cost [CI] | full-kick rate [CI] |
|---|---|---|---|---|---|---|
| det | mean | 200 | 400 | 44.2 [38.8, 49.8] | 376.1 [351.5, 398.6] | 0.123 [0.116, 0.129] |
| mix | cvar0.25 | 200 | 400 | 41.5 [36.2, 47.0] | 375.3 [354.0, 394.5] | 0.121 [0.114, 0.127] |
| mix | mean | 200 | 400 | 47.0 [41.5, 52.5] | 384.5 [359.2, 407.1] | 0.124 [0.118, 0.130] |
| mix | mean+std | 200 | 400 | 44.8 [39.5, 50.2] | 380.7 [357.5, 400.7] | 0.122 [0.116, 0.128] |
| flow | cvar0.25 | 200 | 400 | 35.5 [30.5, 40.8] | 396.3 [373.1, 417.5] | 0.126 [0.120, 0.132] |
| flow | mean | 200 | 400 | 41.0 [36.0, 46.0] | 397.8 [374.6, 415.2] | 0.125 [0.119, 0.131] |
| flow | mean+std | 200 | 400 | 37.2 [32.2, 42.2] | 394.1 [373.1, 413.6] | 0.124 [0.118, 0.131] |

# pairs 300-399 only, seeds 0+1: cells

| head | score | pairs | episodes | success % [CI] | worst-10% cost [CI] | full-kick rate [CI] |
|---|---|---|---|---|---|---|
| det | mean | 100 | 200 | 44.5 [36.5, 52.5] | 377.7 [352.5, 402.0] | 0.125 [0.116, 0.134] |
| mix | cvar0.25 | 100 | 200 | 40.5 [33.0, 48.5] | 374.9 [352.9, 395.7] | 0.122 [0.113, 0.130] |
| mix | mean | 100 | 200 | 46.0 [38.0, 54.0] | 383.9 [355.6, 404.4] | 0.125 [0.116, 0.134] |
| mix | mean+std | 100 | 200 | 41.5 [34.0, 49.5] | 377.8 [352.2, 399.2] | 0.125 [0.116, 0.134] |
| flow | cvar0.25 | 100 | 200 | 36.0 [29.0, 43.5] | 391.2 [363.4, 419.2] | 0.128 [0.120, 0.137] |
| flow | mean | 100 | 200 | 42.0 [35.0, 49.0] | 392.9 [366.8, 411.9] | 0.127 [0.118, 0.136] |
| flow | mean+std | 100 | 200 | 38.0 [31.0, 45.5] | 391.1 [363.7, 413.9] | 0.125 [0.117, 0.134] |

# pairs 100-199 only, seeds 0+1 (as reported before): cells

| head | score | pairs | episodes | success % [CI] | worst-10% cost [CI] | full-kick rate [CI] |
|---|---|---|---|---|---|---|
| det | mean | 100 | 200 | 44.0 [36.5, 51.5] | 366.5 [320.1, 410.9] | 0.121 [0.112, 0.130] |
| mix | cvar0.25 | 100 | 200 | 42.5 [35.5, 50.0] | 371.5 [327.6, 406.3] | 0.120 [0.111, 0.129] |
| mix | mean | 100 | 200 | 48.0 [40.5, 55.5] | 384.1 [327.7, 423.9] | 0.123 [0.114, 0.132] |
| mix | mean+std | 100 | 200 | 48.0 [40.5, 56.0] | 381.0 [335.5, 416.0] | 0.119 [0.110, 0.128] |
| flow | cvar0.25 | 100 | 200 | 35.0 [27.5, 42.5] | 401.3 [361.5, 432.2] | 0.124 [0.116, 0.132] |
| flow | mean | 100 | 200 | 40.0 [33.0, 47.0] | 402.0 [360.5, 431.0] | 0.123 [0.115, 0.132] |
| flow | mean+std | 100 | 200 | 36.5 [29.5, 43.5] | 396.9 [364.2, 426.4] | 0.124 [0.115, 0.132] |

# Paired differences (A - B over the same pairs; 95% pair bootstrap)

| scope | kind | A | B | pairs | change in success [CI] | change in worst-10% cost [CI] (minus is better) |
|---|---|---|---|---|---|---|
| all pairs (100-199 + 300-399), seeds 0+1 | PRE-REGISTERED (seeds 0+1 number) | mix mean+std | det mean | 200 | +0.005 [-0.048, +0.060] | +4.6 [-16.5, +25.2] |
| all pairs (100-199 + 300-399), seeds 0+1 | H1 | mix mean | det mean | 200 | +0.028 [-0.020, +0.075] | +8.3 [-17.1, +31.5] |
| all pairs (100-199 + 300-399), seeds 0+1 | H1 | flow mean | det mean | 200 | -0.033 [-0.087, +0.022] | +21.7 [+3.6, +38.7] |
| all pairs (100-199 + 300-399), seeds 0+1 | H1, best score after the fact | mix mean | det mean | 200 | +0.028 [-0.020, +0.075] | +8.3 [-17.1, +31.5] |
| all pairs (100-199 + 300-399), seeds 0+1 | H1, best score after the fact | flow mean | det mean | 200 | -0.033 [-0.087, +0.022] | +21.7 [+3.6, +38.7] |
| all pairs (100-199 + 300-399), seeds 0+1 | H2 | mix cvar0.25 | mix mean | 200 | -0.055 [-0.098, -0.015] | -9.1 [-28.0, +10.1] |
| all pairs (100-199 + 300-399), seeds 0+1 | H2 | flow cvar0.25 | flow mean | 200 | -0.055 [-0.095, -0.018] | -1.6 [-10.7, +9.2] |
| pairs 300-399 only, seeds 0+1 | PRE-REGISTERED (seeds 0+1 number) | mix mean+std | det mean | 100 | -0.030 [-0.095, +0.030] | +0.1 [-24.7, +23.4] |
| pairs 300-399 only, seeds 0+1 | H1 | mix mean | det mean | 100 | +0.015 [-0.050, +0.080] | +6.2 [-13.7, +21.6] |
| pairs 300-399 only, seeds 0+1 | H1 | flow mean | det mean | 100 | -0.025 [-0.105, +0.055] | +15.2 [-6.0, +34.1] |
| pairs 300-399 only, seeds 0+1 | H1, best score after the fact | mix mean | det mean | 100 | +0.015 [-0.050, +0.080] | +6.2 [-13.7, +21.6] |
| pairs 300-399 only, seeds 0+1 | H1, best score after the fact | flow mean | det mean | 100 | -0.025 [-0.105, +0.055] | +15.2 [-6.0, +34.1] |
| pairs 300-399 only, seeds 0+1 | H2 | mix cvar0.25 | mix mean | 100 | -0.055 [-0.110, +0.000] | -8.9 [-21.9, +7.7] |
| pairs 300-399 only, seeds 0+1 | H2 | flow cvar0.25 | flow mean | 100 | -0.060 [-0.105, -0.015] | -1.7 [-15.1, +13.9] |
| pairs 100-199 only, seeds 0+1 (as reported before) | PRE-REGISTERED (seeds 0+1 number) | mix mean+std | det mean | 100 | +0.040 [-0.045, +0.125] | +14.5 [-23.5, +53.2] |
| pairs 100-199 only, seeds 0+1 (as reported before) | H1 | mix mean | det mean | 100 | +0.040 [-0.030, +0.110] | +17.6 [-41.2, +63.5] |
| pairs 100-199 only, seeds 0+1 (as reported before) | H1 | flow mean | det mean | 100 | -0.040 [-0.115, +0.035] | +35.5 [+1.5, +65.7] |
| pairs 100-199 only, seeds 0+1 (as reported before) | H1, best score after the fact | mix mean | det mean | 100 | +0.040 [-0.030, +0.110] | +17.6 [-41.2, +63.5] |
| pairs 100-199 only, seeds 0+1 (as reported before) | H1, best score after the fact | flow mean | det mean | 100 | -0.040 [-0.115, +0.035] | +35.5 [+1.5, +65.7] |
| pairs 100-199 only, seeds 0+1 (as reported before) | H2 | mix cvar0.25 | mix mean | 100 | -0.055 [-0.120, +0.005] | -12.6 [-52.4, +34.8] |
| pairs 100-199 only, seeds 0+1 (as reported before) | H2 | flow cvar0.25 | flow mean | 100 | -0.050 [-0.110, +0.010] | -0.7 [-14.2, +14.7] |
