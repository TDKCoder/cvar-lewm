#!/usr/bin/env bash
# JOB-META class=medium est_hours=4.0 run=ablate-p015 desc="Ablation, p0.15, seed 0 (weights from main-s0): flow n_euler=1 x {mean, CVaR0.25}, flow CVaR0.5; CVaR0.25 at S=32 for flow and mix"
#
# Prepared by Claude Code on 2026-11-30 (code at the commit that adds this script). Decision 2026-11-30
# "Replan to Thu Dec 3". Body: jobs/lib/main_pipeline.sh (phases, resume, failure handling).
#
# CHANGED 2026-12-01 evening (Rohan): the cvar:0.1 cell (at S = 8 that is the max of 8 samples) is replaced
#   by CVaR_0.25 at S = 32 for flow AND mix. Question: does H2 fail because 8 samples are too few
#   (Proposition 3: the CVaR estimate from S samples) or because the predicted spread is too narrow (H3)?
#   If S = 32 CVaR beats mean where S = 8 CVaR did not, sample count was the problem; if not, the spread.
#   Cells now take an @s<S> suffix (cvar/eval/closed_loop.py parse_cell); S is in the log key, so the
#   S = 32 cells are new cells next to main-s0's S = 8 ones.
# What: p0.15, pairs 100-199, eval seed 0, weights from main-s0 (flow: runs/main-s0/train/flow-p0.15-s0;
#   mix: runs/train-p0.15-s0-es/mix-p0.15-s0, the weights main-s0 evaluated). Flow cells mean@n1,
#   cvar:0.25@n1 (n_euler = 1; Proposition 2: should behave like det), cvar:0.5 (n_euler 4, S = 8) and
#   cvar:0.25@s32; mix cell cvar:0.25@s32. 500 episodes, run dir runs/ablate-p015. The main grid's
#   mean / cvar:0.25 cells (S = 8, n_euler 4) are the comparison (same pairs, CRN).
# SU of the change (2026-12-01; plan time ~linear in samples per candidate, su_plan's get_cost = a + b P;
#   main-s0 measured at p0.15: flow 6.65 s, mix 6.10 s, det 1.04 s per plan call, 1.64 calls per episode):
#   S = 32 -> ~4x: flow ~26.5 s, mix ~23.5 s per plan call -> ~73 min (flow) + ~65 min (mix) per 100
#   episodes; the 3 S = 8 flow cells <= 58 min; + pod start -> ~3.3 h expected -> ~1.65 SU off-peak.
#   est_hours 4.0 (runtime limit 5 h 10 min) covers plan calls ~25% slower than linear. Not measured on a
#   GPU at N = 300 x 32 = 9,600 rollouts per CEM iteration (the A30 timing went to N = 4,800).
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
SKIP_TRAIN="mix-p0.15" REUSE_RUN=train-p0.15-s0-es   # the mix p0.15 weights main-s0 evaluated
EVAL_HEADS="flow mix" CELLS_flow="mean@n1,cvar:0.25@n1,cvar:0.5,cvar:0.25@s32" CELLS_mix="cvar:0.25@s32"
source jobs/lib/main_pipeline.sh
