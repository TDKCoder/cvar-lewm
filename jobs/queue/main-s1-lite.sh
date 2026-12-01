#!/usr/bin/env bash
# JOB-META class=medium est_hours=7 run=main-s1 desc="Seed 1 LITE (fallback): train det/mix/flow at p0.15, p0 (cap 40); main grid pairs 100-199 at p0.15, p0 only"
#
# Prepared by Claude Code on 2026-11-30 (code at the commit that adds this script). Decision 2026-11-30
# "Replan to Thu Dec 3". Body: jobs/lib/main_pipeline.sh (phases, resume, failure handling).
#
# What: main-s1 restricted to p in {0.15, 0} (the fallback if the budget looks short Tue morning).
#   Same run dir runs/main-s1, so a later main-s1 adds only p0.05. 1,400 grid episodes.
# SU: expected 4.0 GPU-h -> 2.5 SU off-peak (with 1.25x buffer); pessimistic 6.7 GPU-h -> 4.2 SU.
#   est_hours 7.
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
RUN_ID=main-s1 SEED=1 PS="0.15 0" TRAIN=1   # same run dir as main-s1: either job resumes the other
source jobs/lib/main_pipeline.sh
