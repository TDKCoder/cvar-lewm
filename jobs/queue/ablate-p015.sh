#!/usr/bin/env bash
# JOB-META class=medium est_hours=1.75 run=ablate-p015 desc="Flow ablation, p0.15, seed 0 (weights from main-s0): n_euler=1 x {mean, CVaR0.25}; CVaR alpha 0.1 and 0.5 (n_euler 4)"
#
# Prepared by Claude Code on 2026-11-30 (code at the commit that adds this script). Decision 2026-11-30
# "Replan to Thu Dec 3". Body: jobs/lib/main_pipeline.sh (phases, resume, failure handling).
#
# What: flow head p0.15 seed 0 from runs/main-s0/train/flow-p0.15-s0/final.pt (submit AFTER main-s0
#   has trained it), p0.15, pairs 100-199, eval seed 0, S = 8: cells mean@n1, cvar:0.25@n1 (n_euler = 1;
#   Proposition 2: should behave like det) and cvar:0.1, cvar:0.5 (n_euler 4). 400 episodes, run dir
#   runs/ablate-p015. The main grid's mean / cvar:0.25 at n_euler 4 are the comparison (same pairs, CRN).
# SU (re-estimated 2026-12-01 from main-s0's measured phases, runs/main-s0/env.txt, A5000): a flow cell at
#   p0.15 took 19.4 min per 100 episodes (eval-p0.15-flow: 3 cells in 58.2 min; 6.65 s per plan call x 1.64
#   calls per episode). 4 cells (the n_euler = 1 ones are at most as slow) + pod start ~2 min -> <= 80 min
#   -> <= 0.67 SU off-peak. est_hours 1.75 (runtime limit 141 min): the old 1.0 (limit 85 min) was too
#   tight, and a runtime-limit stop (exit 75) would stop the chain before main-s1-lite.
#   (Old estimate, from su_plan: expected 0.7 GPU-h -> 0.5 SU off-peak.)
#
# CPU smoke + resume tests (worker, 2026-11-30 18:43-18:51, tests/main_jobs_smoke.sh, log runs/_bg/smoke-main3.log;
#   smoke data, 2 pairs, CEM 30 x 3, heads trained <= 8 epochs of 5 steps):
#   main-s0: exit 0; 12 phases exit 0 (train-p0.15 = flow only; det/mix p0.15 evaluated from the reuse
#     dir); 42 episodes = 3 p x 7 cells x 2 pairs.
#   main-s1-lite: SIGTERM after 4 grid episodes -> python stopped between episodes 4.1 s later, phase
#     exit 75, job exit 75; rerun -> exit 0, 28 episodes, no duplicates.
#   main-s1 on the same run dir: skipped everything lite finished, added p0.05 -> 42 episodes.
#   ablate-p015: exit 0, 8 episodes, cells (mean@n1, n=1), (cvar:0.25@n1, n=1), (cvar:0.1), (cvar:0.5).
#   Records: no duplicate keys, det S = 1, train seed = eval seed, CRN (first plan seed identical across
#   all cells of a pair). MAIN_JOBS_RECORDS PASS. Training resume itself: tests/train_heads_resume.sh,
#   tests/train_heads_cap40.sh (bit-exact). Not smoke-tested: the 1.5 GB quota probe (GPU path only).
#
# The GPU pod runs the copy inside a code snapshot (cvl-snapshots/<name>/jobs/submitted/).
# SMOKE=1 runs it on CPU with tiny settings (worker-pod test): tests/main_jobs_smoke.sh.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
RUN_ID=ablate-p015 SEED=0 PS="0.15" TRAIN=0 CKPT_RUN=main-s0
EVAL_HEADS="flow" CELLS_flow="mean@n1,cvar:0.25@n1,cvar:0.1,cvar:0.5"
source jobs/lib/main_pipeline.sh
