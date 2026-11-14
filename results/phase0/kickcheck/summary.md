| condition | n | success [95% Wilson] | kicks/step: fired ; full [95% CI] | steps between replans |
|---|---|---|---|---|
| p0 | 50 | 0.880 [0.762, 0.944] | 0.000 ; 0.000 [0.000, 0.000] | [25] |
| p0.05-large | 50 | 0.600 [0.462, 0.724] | 0.050 ; 0.035 [0.027, 0.043] | [25] |
| p0.05-medium | 50 | 0.760 [0.626, 0.857] | 0.054 ; 0.038 [0.029, 0.048] | [25] |
| p0.15-large | 50 | 0.280 [0.175, 0.417] | 0.156 ; 0.116 [0.102, 0.130] | [25] |
| p0.15-medium | 50 | 0.560 [0.423, 0.688] | 0.158 ; 0.122 [0.105, 0.140] | [25] |

| paired drop vs p0 | pairs | drop [95% CI over pairs] | pairs lost / gained |
|---|---|---|---|
| p0.05-medium | 50 | +0.120 [+0.020, +0.220] | 7 / 1 |
| p0.15-medium | 50 | +0.320 [+0.180, +0.480] | 18 / 2 |
| p0.05-large | 50 | +0.280 [+0.140, +0.420] | 15 / 1 |
| p0.15-large | 50 | +0.600 [+0.460, +0.740] | 30 / 0 |

Rule (drop >= 0.10, CI excludes 0, success at p0.15 >= 0.30): medium: QUALIFIES; large: fails success_p015_ge_0.30
**Verdict: use medium.**

Planner CRN / drift (cuda): {"device": "cuda", "first_plan_max_abs_diff_across_conditions": {"max": 0.0, "n_pairs": 50, "n_pairs_exact": 50}, "repeat_pair0_p0": {"same_length": true, "max_abs_diff": 0.0, "same_success": true}}
