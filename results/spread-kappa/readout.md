# Cells (p0.15, seed 0, 100 pairs)

| head | score | success % [CI] | worst-10% cost [CI] | full-kick rate [CI] |
|---|---|---|---|---|
| det | mean | 45 [35, 54] | 350.0 [297.8, 400.9] | 0.121 [0.110, 0.132] |
| mix | mean | 49 [39, 59] | 391.3 [307.1, 445.1] | 0.126 [0.114, 0.138] |
| mix | mean@k1.15 | 52 [42, 62] | 367.2 [302.8, 424.8] | 0.120 [0.108, 0.132] |
| mix | cvar0.25 | 44 [34, 54] | 363.8 [291.8, 416.8] | 0.123 [0.111, 0.135] |
| mix | cvar0.25@k1.15 | 31 [22, 40] | 371.9 [328.6, 412.1] | 0.117 [0.105, 0.129] |
| flow | mean | 39 [30, 49] | 405.6 [342.6, 440.6] | 0.125 [0.114, 0.136] |
| flow | mean@k1.3 | 33 [24, 43] | 424.8 [366.6, 452.4] | 0.123 [0.111, 0.135] |
| flow | cvar0.25 | 33 [24, 42] | 408.8 [347.3, 442.6] | 0.123 [0.113, 0.134] |
| flow | cvar0.25@k1.3 | 24 [16, 33] | 398.2 [349.6, 429.7] | 0.124 [0.113, 0.135] |

# Paired differences (A - B)

| comparison | A | B | success A / B | change in success [CI] | change in worst-10% cost [CI] (minus is better) |
|---|---|---|---|---|---|
| CVaR@k vs mean@k | mix cvar0.25@k1.15 | mix mean@k1.15 | 31 / 52 | -0.21 [-0.31, -0.11] | +5 [-52, +68] |
| CVaR@k vs CVaR (kappa 1) | mix cvar0.25@k1.15 | mix cvar0.25 | 31 / 44 | -0.13 [-0.22, -0.04] | +8 [-42, +69] |
| mean@k vs mean (kappa 1) | mix mean@k1.15 | mix mean | 52 / 49 | +0.03 [-0.07, +0.13] | -24 [-60, +31] |
| CVaR@k vs mean (kappa 1) | mix cvar0.25@k1.15 | mix mean | 31 / 49 | -0.18 [-0.29, -0.07] | -19 [-78, +61] |
| mean@k vs det | mix mean@k1.15 | det mean | 52 / 45 | +0.07 [-0.05, +0.19] | +17 [-45, +82] |
| CVaR@k vs det | mix cvar0.25@k1.15 | det mean | 31 / 45 | -0.14 [-0.26, -0.02] | +22 [-35, +77] |
| CVaR@k vs mean@k | flow cvar0.25@k1.3 | flow mean@k1.3 | 24 / 33 | -0.09 [-0.17, +0.00] | -27 [-64, +8] |
| CVaR@k vs CVaR (kappa 1) | flow cvar0.25@k1.3 | flow cvar0.25 | 24 / 33 | -0.09 [-0.19, +0.00] | -11 [-40, +20] |
| mean@k vs mean (kappa 1) | flow mean@k1.3 | flow mean | 33 / 39 | -0.06 [-0.15, +0.02] | +19 [-4, +45] |
| CVaR@k vs mean (kappa 1) | flow cvar0.25@k1.3 | flow mean | 24 / 39 | -0.15 [-0.25, -0.05] | -7 [-40, +26] |
| mean@k vs det | flow mean@k1.3 | det mean | 33 / 45 | -0.12 [-0.22, -0.02] | +75 [+18, +128] |
| CVaR@k vs det | flow cvar0.25@k1.3 | det mean | 24 / 45 | -0.21 [-0.32, -0.10] | +48 [+6, +88] |
