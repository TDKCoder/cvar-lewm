#!/usr/bin/env bash
# JOB-META class=medium est_hours=1.6 run=spread-kappa desc="Spread-corrected ablation, p0.15, seed-0 weights, pairs 100-199, S=8: mix {mean, CVaR0.25}@k1.15, flow {mean, CVaR0.25}@k1.3"
#
# Plan, predictions and read-outs: EXPERIMENTS 2026-12-02 "Plan and predictions: spread-kappa and p015-more-pairs" (fac1fc3) and
# its Amendment 1 (finer kappa grid). Body: jobs/lib/main_pipeline.sh.
#
# kappa: after every rollout step z_s <- zbar + kappa (z_s - zbar). Picked on the H3 truth (p0.15, S = 32, n = 4, pairs 0-97, not the
#   test pairs): mix 1.15 (spread ratio 1.01), flow 1.3 (1.06); results/h3/kappa/. kappa = 1 is today's planner, bit for bit
#   (tests/test_risk_cost.py), so the kappa = 1 comparison cells are main-s0's S = 8 ones.
# What: 400 episodes, run dir runs/spread-kappa. Weights: flow main-s0, mix train-p0.15-s0-es (the ones main-s0 evaluated).
# SU (measured, A5000, p0.15, 100 episodes per S = 8 cell): mix 50.6/3 = 16.9 min, flow 58.2/3 = 19.4 min -> 2 x 16.9 + 2 x 19.4 = 73 min
#   + start ~2 -> ~1.25 h -> ~0.63 SU off-peak, 1.25 SU peak. The kappa step adds one mean per rollout step (negligible; not measured on GPU).
#   est_hours 1.6 -> runtime limit 2 h 10 min.
# CPU smoke: tests/kappa_pairs_smoke.sh.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
RUN_ID=spread-kappa SEED=0 PS="0.15" TRAIN=0 CKPT_RUN=main-s0
SKIP_TRAIN="mix-p0.15" REUSE_RUN=train-p0.15-s0-es   # the mix p0.15 weights main-s0 evaluated
EVAL_HEADS="mix flow" CELLS_mix="mean@k1.15,cvar:0.25@k1.15" CELLS_flow="mean@k1.3,cvar:0.25@k1.3"
source jobs/lib/main_pipeline.sh
