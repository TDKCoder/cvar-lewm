# seed 1: every cell

| head | score | p | success % [CI] | worst-10% cost [CI] | full-kick rate |
|---|---|---|---|---|---|
| ref | mean | 0 | 86 [79, 93] | 115.7 [67.6, 178.7] | 0.000 |
| det | mean | 0 | 94 [89, 98] | 111.6 [45.8, 193.3] | 0.000 |
| mix | cvar0.25 | 0 | 86 [79, 92] | 187.3 [85.4, 302.0] | 0.000 |
| mix | mean | 0 | 93 [88, 98] | 163.6 [67.6, 282.3] | 0.000 |
| mix | mean+std | 0 | 89 [82, 95] | 176.7 [77.0, 308.5] | 0.000 |
| flow | cvar0.25 | 0 | 91 [85, 96] | 85.3 [40.1, 158.1] | 0.000 |
| flow | mean | 0 | 91 [85, 96] | 95.4 [37.1, 189.9] | 0.000 |
| flow | mean+std | 0 | 89 [83, 95] | 135.3 [50.3, 239.0] | 0.000 |
| ref | mean | 0.15 | 49 [39, 59] | 379.0 [308.1, 421.4] | 0.121 |
| det | mean | 0.15 | 43 [33, 53] | 380.7 [313.1, 436.8] | 0.121 |
| mix | cvar0.25 | 0.15 | 41 [31, 51] | 371.4 [329.3, 412.3] | 0.116 |
| mix | mean | 0.15 | 47 [37, 57] | 376.1 [317.2, 414.1] | 0.121 |
| mix | mean+std | 0.15 | 43 [33, 53] | 384.6 [332.7, 418.2] | 0.117 |
| flow | cvar0.25 | 0.15 | 37 [28, 46] | 393.4 [352.3, 431.2] | 0.125 |
| flow | mean | 0.15 | 41 [31, 51] | 396.1 [353.7, 429.4] | 0.122 |
| flow | mean+std | 0.15 | 36 [27, 46] | 398.1 [356.1, 433.3] | 0.121 |

# seeds 0+1: every cell

| head | score | p | success % [CI] | worst-10% cost [CI] | full-kick rate |
|---|---|---|---|---|---|
| ref | mean | 0 | 86 [80, 92] | 123.5 [66.6, 202.1] | 0.000 |
| det | mean | 0 | 94 [90, 97] | 111.4 [63.3, 165.8] | 0.000 |
| mix | cvar0.25 | 0 | 86 [80, 92] | 162.3 [72.4, 270.2] | 0.000 |
| mix | mean | 0 | 92 [88, 96] | 124.3 [59.0, 219.7] | 0.000 |
| mix | mean+std | 0 | 90 [84, 94] | 141.8 [60.7, 252.1] | 0.000 |
| flow | cvar0.25 | 0 | 88 [84, 93] | 112.0 [57.7, 191.3] | 0.000 |
| flow | mean | 0 | 90 [84, 94] | 120.8 [58.5, 218.9] | 0.000 |
| flow | mean+std | 0 | 89 [84, 94] | 130.1 [66.8, 219.3] | 0.000 |
| ref | mean | 0.15 | 47 [40, 55] | 403.3 [350.6, 441.4] | 0.120 |
| det | mean | 0.15 | 44 [36, 52] | 366.5 [320.1, 410.9] | 0.121 |
| mix | cvar0.25 | 0.15 | 42 [36, 50] | 371.5 [327.6, 406.3] | 0.120 |
| mix | mean | 0.15 | 48 [40, 56] | 384.1 [327.7, 423.9] | 0.123 |
| mix | mean+std | 0.15 | 48 [40, 56] | 381.0 [335.5, 416.0] | 0.119 |
| flow | cvar0.25 | 0.15 | 35 [28, 42] | 401.3 [361.5, 432.2] | 0.124 |
| flow | mean | 0.15 | 40 [33, 47] | 402.0 [360.5, 431.0] | 0.123 |
| flow | mean+std | 0.15 | 36 [30, 44] | 396.9 [364.2, 426.4] | 0.124 |

# Paired differences (A - B over the same 100 pairs; 95% pair bootstrap)

Best score = highest success at that p, picked after seeing the results (optimistic).

| seeds | kind | p | A | B | change in success [CI] | change in worst-10% cost [CI] |
|---|---|---|---|---|---|---|
| seed 1 | best score - det | 0.15 | mix mean | det mean | +0.04 [-0.06, +0.14] | -5 [-69, +46] |
| seed 1 | mean - det | 0.15 | mix mean | det mean | +0.04 [-0.06, +0.14] | -5 [-69, +46] |
| seed 1 | CVaR - mean | 0.15 | mix cvar0.25 | mix mean | -0.06 [-0.14, +0.02] | -5 [-28, +33] |
| seed 1 | best score - det | 0.15 | flow mean | det mean | -0.02 [-0.13, +0.09] | +15 [-28, +62] |
| seed 1 | mean - det | 0.15 | flow mean | det mean | -0.02 [-0.13, +0.09] | +15 [-28, +62] |
| seed 1 | CVaR - mean | 0.15 | flow cvar0.25 | flow mean | -0.04 [-0.14, +0.05] | -3 [-25, +29] |
| seed 1 | best score - det | 0 | mix mean | det mean | -0.01 [-0.07, +0.05] | +52 [-24, +139] |
| seed 1 | mean - det | 0 | mix mean | det mean | -0.01 [-0.07, +0.05] | +52 [-24, +139] |
| seed 1 | CVaR - mean | 0 | mix cvar0.25 | mix mean | -0.07 [-0.13, -0.02] | +24 [-56, +100] |
| seed 1 | best score - det (tie: cvar0.25,mean) | 0 | flow cvar0.25 | det mean | -0.03 [-0.10, +0.04] | -26 [-107, +43] |
| seed 1 | mean - det | 0 | flow mean | det mean | -0.03 [-0.10, +0.04] | -16 [-105, +72] |
| seed 1 | CVaR - mean | 0 | flow cvar0.25 | flow mean | +0.00 [-0.03, +0.03] | -10 [-36, +11] |
| seed 1 | PRE-REGISTERED mix mean+std - det | 0.15 | mix mean+std | det mean | +0.00 [-0.10, +0.10] | +4 [-42, +43] |
| seeds 0+1 | best score - det (tie: mean,mean+std) | 0.15 | mix mean | det mean | +0.04 [-0.03, +0.11] | +18 [-41, +64] |
| seeds 0+1 | mean - det | 0.15 | mix mean | det mean | +0.04 [-0.03, +0.11] | +18 [-41, +64] |
| seeds 0+1 | CVaR - mean | 0.15 | mix cvar0.25 | mix mean | -0.06 [-0.12, +0.01] | -13 [-52, +35] |
| seeds 0+1 | best score - det | 0.15 | flow mean | det mean | -0.04 [-0.12, +0.04] | +35 [+2, +66] |
| seeds 0+1 | mean - det | 0.15 | flow mean | det mean | -0.04 [-0.12, +0.04] | +35 [+2, +66] |
| seeds 0+1 | CVaR - mean | 0.15 | flow cvar0.25 | flow mean | -0.05 [-0.11, +0.01] | -1 [-14, +15] |
| seeds 0+1 | best score - det | 0 | mix mean | det mean | -0.01 [-0.06, +0.03] | +13 [-44, +80] |
| seeds 0+1 | mean - det | 0 | mix mean | det mean | -0.01 [-0.06, +0.03] | +13 [-44, +80] |
| seeds 0+1 | CVaR - mean | 0 | mix cvar0.25 | mix mean | -0.06 [-0.10, -0.02] | +38 [-18, +99] |
| seeds 0+1 | best score - det | 0 | flow mean | det mean | -0.04 [-0.10, +0.01] | +9 [-49, +86] |
| seeds 0+1 | mean - det | 0 | flow mean | det mean | -0.04 [-0.10, +0.01] | +9 [-49, +86] |
| seeds 0+1 | CVaR - mean | 0 | flow cvar0.25 | flow mean | -0.01 [-0.04, +0.03] | -9 [-49, +32] |
| seeds 0+1 | PRE-REGISTERED mix mean+std - det | 0.15 | mix mean+std | det mean | +0.04 [-0.04, +0.12] | +14 [-24, +53] |
| seed 0 | PRE-REGISTERED mix mean+std - det | 0.15 | mix mean+std | det mean | +0.08 [-0.03, +0.19] | +26 [-37, +84] |

# Difference in differences vs det (success, p0.15 minus p0)

| seeds | head, score | DiD [CI] |
|---|---|---|
| seed 0 | mix mean | +0.06 [-0.05, +0.17] |
| seed 0 | mix mean+std | +0.12 [-0.00, +0.25] |
| seed 0 | mix cvar0.25 | +0.06 [-0.06, +0.18] |
| seed 0 | flow mean | +0.00 [-0.12, +0.12] |
| seed 0 | flow mean+std | -0.03 [-0.15, +0.09] |
| seed 0 | flow cvar0.25 | -0.04 [-0.17, +0.09] |
| seed 1 | mix mean | +0.05 [-0.07, +0.17] |
| seed 1 | mix mean+std | +0.05 [-0.08, +0.18] |
| seed 1 | mix cvar0.25 | +0.06 [-0.06, +0.18] |
| seed 1 | flow mean | +0.01 [-0.11, +0.13] |
| seed 1 | flow mean+std | -0.02 [-0.13, +0.10] |
| seed 1 | flow cvar0.25 | -0.03 [-0.14, +0.08] |
| seeds 0+1 | mix mean | +0.06 [-0.03, +0.14] |
| seeds 0+1 | mix mean+std | +0.09 [-0.02, +0.19] |
| seeds 0+1 | mix cvar0.25 | +0.06 [-0.03, +0.15] |
| seeds 0+1 | flow mean | +0.01 [-0.08, +0.10] |
| seeds 0+1 | flow mean+std | -0.03 [-0.12, +0.07] |
| seeds 0+1 | flow cvar0.25 | -0.04 [-0.13, +0.06] |
