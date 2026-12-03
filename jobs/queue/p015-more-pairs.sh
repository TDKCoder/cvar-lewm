#!/usr/bin/env bash
# JOB-META class=medium est_hours=4.6 run=p015-more-pairs desc="More pairs at p0.15, eval only: seed-0 and seed-1 weights, fresh pairs 300-399: det mean; mix and flow x {mean, mean+std, CVaR0.25}"
#
# Lower priority, for the final report. Plan and read-out: EXPERIMENTS 2026-12-02 "Plan and predictions: spread-kappa and p015-more-pairs".
#
# Pairs: ours 300-399 (100). Clean: no run log has used a pair above 199; none of their 98 expert episodes occurs in ours 0-199 (kick
#   calibration, H3, main grid) or in upstream's 50 eval pairs (the spread study); all their episodes are in excluded_episodes, so no
#   training or validation data comes from them. (Pairs 200-299 were rejected: one shares an expert episode with a pair below 200.)
# What: p0.15 medium, 7 cells x 100 pairs x 2 training seeds = 1,400 episodes; eval seed = training seed (same CEM and kick seeds scheme).
#   Seed 0: flow from main-s0, det and mix p0.15 from train-p0.15-s0-es (the weights main-s0 evaluated). Seed 1: all from main-s1.
# SU (measured, A5000, 100 pairs at p0.15): seed-0 phases det 3.4 + flow 58.2 + mix 50.6 = 112 min; seed-1 3.2 + 57.1 + 49.7 = 110 min
#   -> 222 min + start ~2 -> ~3.7 h -> ~1.9 SU off-peak, 3.7 SU peak. est_hours 4.6 -> runtime limit 5 h 55 min.
# CPU smoke: tests/kappa_pairs_smoke.sh.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
RUN_ID=p015-more-pairs SEED=0 PS="0.15" TRAIN=0 SEEDS="0 1"
EVAL_ARGS="--pair-offset 300 --pairs 100"
seed_config() {
  case "$1" in
    0) CKPT_RUN=main-s0 SKIP_TRAIN="det-p0.15 mix-p0.15" REUSE_RUN=train-p0.15-s0-es ;;
    1) CKPT_RUN=main-s1 ;;
  esac
}
source jobs/lib/main_pipeline.sh
