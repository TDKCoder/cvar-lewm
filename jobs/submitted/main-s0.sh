#!/usr/bin/env bash
# JOB-META class=medium est_hours=9 run=main-s0 desc="Seed 0: train flow p0.15 (cap 40) + det/mix/flow p0, p0.05; main grid pairs 100-199, det + mix/flow x {mean, mean+std, CVaR0.25}, p0.15 -> p0 -> p0.05"
#
# Prepared by Claude Code on 2026-11-30 (code at the commit that adds this script). Decision 2026-11-30
# "Replan to Thu Dec 3". Body: jobs/lib/main_pipeline.sh (phases, resume, failure handling).
#
# What (run dir runs/main-s0; train/ = heads, grid/episodes.jsonl = the grid):
#   p0.15: train flow (cap 40; det and mix p0.15 come from runs/train-p0.15-s0-es, final by patience);
#          eval det (mean), flow x {mean, mean+std, cvar:0.25}, mix x the same; 100 pairs (100-199) each
#   p0:    train flow, det, mix; eval the same 7 cells       p0.05: the same
#   S = 8, flow n_euler = 4, eval seed 0 (kick + CEM base seed), CRN as in the kick check.
#   2,100 grid episodes. Checks: 1.5 GB quota probe; 40 chunks per condition.
# SU (results/phase0/su_plan.md; A5000 timings from train-p0.15-s0-es; medium = 0.5 SU/h off-peak):
#   expected 5.7 GPU-h -> 3.6 SU off-peak with the 1.25x buffer (2.9 without); pessimistic (every head
#   40 epochs, 2 plan calls per episode) 8.8 GPU-h -> 5.5 SU. Started 01:05 it ends ~06:50 (pess. ~09:55).
#   est_hours 9 -> runtime limit 11.4 h. Submitted by the chain
#   scripts/submit_at.sh 01:05 ref-pretrained-pusht main-s0 ablate-p015 main-s1-lite (after the ref resume)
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
RUN_ID=main-s0 SEED=0 PS="0.15 0 0.05" TRAIN=1
SKIP_TRAIN="det-p0.15 mix-p0.15" REUSE_RUN=train-p0.15-s0-es   # chosen by patience at the 20-epoch cap: final (decision 2026-11-30)
source jobs/lib/main_pipeline.sh
