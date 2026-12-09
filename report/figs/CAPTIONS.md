# Figure captions (report/figs; made by `analysis/report_figs.py`)

All figures: 95% percentile-bootstrap intervals over eval pairs (all episodes of a pair resampled together). Each training seed's
heads were trained once, so intervals do not include training-run variation. Colors: det gray, mix blue, flow orange.

**final_forest_success.pdf (main H1/H2 figure).** Paired differences in success at p = 0.15, A − B over the same 200 eval pairs
(pairs 100–199 and 300–399) and both training seeds (400 episodes per cell). Top: each stochastic head against det (H1); the first row
is the pre-registered comparison, mix mean+std − det, +0.005 [−0.048, +0.060]. Bottom: CVaR_0.25 − mean within each head (H2):
−0.055 for both heads, intervals excluding 0. Source: `results/final-p015/diffs.csv` (rows "all pairs").

**final_p015_cells.pdf.** p = 0.15, final: pairs 100–199 + 300–399, seeds 0 + 1 (400 episodes per cell). Left: success rate; right:
worst-10% final latent cost (lower is better) for all 7 cells; dashed line: det. Per-cell 95% CIs. Comparisons are paired over the same
200 pairs and are much tighter; see the paired-difference plot. Source: `results/final-p015/cells_all_pairs.csv`.

**final_forest_worst10.pdf.** As the main figure, for the worst-10% final cost (A − B; below 0 means A is better). Flow mean has a higher
worst-10% cost than det (+21.7 [+3.6, +38.7]); CVaR does not lower it for either head. Source: `results/final-p015/diffs.csv`.

**spread_vs_euler.pdf.** Predicted / true spread of the final cost (1 = right size) for the flow head against the number of Euler steps n,
on the 62 H3 items (S = 32 samples, 32 simulator rollouts each; seed-0 weights). (a) p = 0.05 and 0.15, with the midterm's 1-D toy
(exact velocity field; sample std / target) for comparison; (b) p = 0, where the true spread is almost zero. The ratio is 0.27–0.36 at
n = 1, not 0, and levels off near 0.5. Source: `results/h3/euler/euler_steps.csv`.

**h3_spread_coverage.pdf.** H3 for the two stochastic heads and both training seeds (filled: seed 0, open: seed 1), S = 32, n = 4, 62
items. (a) Spread ratio at p = 0.15 (1 = right size); (b) coverage of the predicted central 80% cost interval at p = 0.15 (dashed: 0.753, what
a perfect model reaches with 32 samples); (c) spread ratio at p = 0. Both heads predict about half the true spread under kicks and far too
much without them, in both seeds. Source: `results/h3/seed1/h3_by_seed.csv`.

**kappa_cells.pdf.** Spread-corrected planning at p = 0.15 (seed 0, pairs 100–199, S = 8, 100 episodes per cell): predicted samples are
pushed away from their mean by kappa after every rollout step (mix 1.15, flow 1.3, chosen so the predicted spread matches the truth on the
62 H3 items; fitted and measured on the same items). @k cells next to the kappa = 1 cells. Left: success; right: worst-10% final cost. With the
spread corrected, CVaR's success fell further (mix 31% vs 44%). Source: `results/spread-kappa/cells.csv`.

**success_vs_p_pooled.pdf.** Success against kick probability p (0 and 0.15), seeds 0 + 1 pooled, pairs 100–199 (200 episodes per point),
one panel per planning score; det (gray, mean score in every panel) and pretrained LeWM (black dashed) for reference. Below each p: the
realized full-size kick rate per step. Source: `results/main-s1/tables/cells_seeds0_1.csv`.
