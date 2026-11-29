| condition | n | success [95% Wilson] | kicks/step: fired ; full [95% CI] | steps between replans |
|---|---|---|---|---|
| p0 | 50 | 0.840 [0.715, 0.917] | 0.000 ; 0.000 [0.000, 0.000] | [25] |
| p0.05-large | 50 | 0.480 [0.348, 0.615] | 0.047 ; 0.030 [0.022, 0.038] | [25] |
| p0.05-medium | 50 | 0.780 [0.648, 0.872] | 0.046 ; 0.032 [0.023, 0.040] | [25] |
| p0.15-large | 50 | 0.260 [0.159, 0.396] | 0.154 ; 0.113 [0.097, 0.128] | [25] |
| p0.15-medium | 50 | 0.420 [0.294, 0.558] | 0.154 ; 0.122 [0.105, 0.138] | [25] |

| paired drop vs p0 | pairs | drop [95% CI over pairs] | pairs lost / gained |
|---|---|---|---|
| p0.05-medium | 50 | +0.060 [-0.040, +0.160] | 5 / 2 |
| p0.15-medium | 50 | +0.420 [+0.260, +0.580] | 23 / 2 |
| p0.05-large | 50 | +0.360 [+0.240, +0.500] | 18 / 0 |
| p0.15-large | 50 | +0.580 [+0.440, +0.720] | 29 / 0 |

Rule (drop >= 0.10, CI excludes 0, success at p0.15 >= 0.30): medium: QUALIFIES; large: fails success_p015_ge_0.30
**Verdict: use medium.**

Planner CRN / drift (cuda): {"device": "cuda", "first_plan_max_abs_diff_across_conditions": {"max": 0.0, "n_pairs": 50, "n_pairs_exact": 50}, "repeat_pair0_p0": {"same_length": true, "max_abs_diff": 0.0, "same_success": true}}
