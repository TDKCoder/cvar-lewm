#!/usr/bin/env bash
# JOB-META class=medium est_hours=1.5 desc="Train det, mix, flow heads at p = 0.15, seed 0 (<= 20 epochs each, early stop patience 3, best-val weights); fresh run dir train-p0.15-s0-es"
#
# Prepared by Claude Code on 2026-11-29; recipe changed and requeued 2026-11-30 (decision 2026-11-30
# "Head training: <= 20 epochs, early stopping"). The 2026-11-30 14:13 run (100-epoch recipe, run dir
# train-p0.15-s0) was stopped by Rohan after ~3 det epochs: 17.1 ms/step on an A5000, det val_loss flat
# from epoch 1 (0.06931, 0.06890, 0.06956) while train loss fell (0.080 -> 0.066). That dir is kept as
# the timing record; this job starts all three heads fresh in train-p0.15-s0-es.
# SUBMIT ONLY AFTER collect-main-grid has finished (1 GPU per namespace; needs its cond-p0.15 data).
# Decisions: 2026-11-29 "Replan to Dec 10" (first training job = seed 0, all three heads at p = 0.15;
# no separate timing job) and "Trunk boundary approved" (pretrained trunk incl. pred_proj; det W = I;
# mixture I + N(0, 0.0065^2), logits 0; train()/eval() identical for all heads).
#
# What: python -m cvar.predictors.train_heads on $STABLEWM_HOME/pusht/data/main-grid-v1/cond-p0.15,
# heads det -> mix -> flow, one run each (runs/train-p0.15-s0-es/<head>-p0.15-s0/). Upstream's optimizer
# (AdamW 5e-5, wd 1e-3, batch 128, clip 1.0, bf16 autocast); at most 20 epochs, val every epoch (fixed
# draws), early stop after 3 epochs without a new best val_loss, final.pt = best-val epoch's weights,
# chosen epoch in done.json and log ("CHOSEN epoch"). cond-p0.15 has 438,462 windows (416,763 train,
# 21,699 val; validation uses the first 20,000) -> 3,255 steps/epoch, <= 65,100 steps per run; same data
# order for every head. metrics.jsonl logs GPU-synchronized seconds per step every 100 steps; done.json
# has the median step time and a planning-shaped rollout timing
# (N = 300 x S; S = 1 det, 8 mix/flow; flow 4 Euler steps), which re-sizes the other 6 runs and the
# main grid (rerun cvar/eval/su_plan.py with the measured numbers).
# Resume: wall-clock checkpoints every 15 min; SIGTERM or a termination warning -> checkpoint, exit 75;
# a resubmission resumes the unfinished run and skips finished ones (done.json).
#
# SU ESTIMATE (medium: 1 SU/GPU-h peak, 0.5 off-peak 1 AM-4 PM Pacific). MEASURED 2026-11-30: det
# 17.1 ms/step on an A5000 -> 3,255 steps = 56 s per epoch (+ ~5 s validation on 20,000 windows).
# mix and flow are not measured; assume 17.1 ms (mix) and 1.3x = 22 ms (flow, MLP + loss on top).
#   Worst case, no early stop (20 epochs each): det 20.3 min + mix 20.3 + flow 25.8 = 66 min
#   Early stop (det's val was flat from epoch 1 -> stops after epoch 4; assume ~8 epochs for mix/flow):
#     det 4 + mix 8 + flow 10 min = ~22 min
#   + venv ~3 min + data/model load ~2 min + rollout timing ~1 min per head; x1.25 buffer
#   => expected ~0.7 GPU-h -> 0.35 SU off-peak / 0.7 SU peak; worst case ~1.5 GPU-h -> 0.75 / 1.5 SU.
#   est_hours 1.5 (pod limit ~5.8 h). A run that crosses 16:00 bills the rest at peak.
#   Watch the step-time lines: if flow runs > 35 ms/step or one head's epoch takes > 2 min, tell Claude.
#
# CPU smoke + resume test (2026-11-30 recipe, worker, tests/train_heads_resume.sh, log runs/_bg/smoke-train-es2.log):
#   1. SMOKE=1 job: exit 0, 3 x done.json; real smoke val -> det/mix stop after epoch 4 (chosen 1),
#      flow after epoch 7 (chosen 4); "CHOSEN epoch" logged per head.
#   2. Fake val 0.5,0.4,0.41,0.42,0.43 -> all 3 heads chosen epoch 2, 5 epochs run, early stop, step 25;
#      SIGTERM after mix step 12 -> checkpoint 0.4 s later, exit 75; rerun resumes at step 12; final weights
#      identical to the uninterrupted run AND to a run of exactly 2 epochs (final = best epoch); no ckpt/ or
#      best.pt left. EARLYSTOP_BITEXACT_RESUME PASS.
#   3. Job-level timeout -s TERM at 12 s: "phase train exit 75 (2.0 s after SIGTERM)", "interrupted";
#      rerun skips det, finishes mix and flow.
#   4. Real cond-p0.15 data: validate() twice on the same weights with RNG use in between -> identical
#      val_loss (flow and mix), state_dict incl. BN buffers untouched. FIXED_DRAW_VAL PASS. Flow smoke on
#      real data (5-step epochs, 256 val windows): val 2.0057 -> 1.9952 over 8 epochs, exit 0.
# CPU smoke test (2026-11-29, 100-epoch recipe): SMOKE=1 bash jobs/queue/train-heads-p015-s0.sh (worker; 3 heads x
#                  <= 40 steps, batch 16) -> exit 0 in 26 s, 3 x done.json. Also on the real cond-p0.15 data
#                  (--smoke --max-steps 10): exit 0, 438,462 windows, params 11,777,390 / 12,038,326 / 12,567,854.
#                  tests/test_heads.py 9 passed; step0_check PASS (det at step 0 = pretrained, MSE 1.592435).
# Resume test (2026-11-29): tests/train_heads_resume.sh. Bit-exact: SIGTERM after mix step 9 -> checkpoint 0.4 s later,
#                  exit 75; rerun skips det, resumes mix at step 9; final weights of all 3 heads identical
#                  to an uninterrupted run (max diff 0). Job level: timeout -s TERM at 6/11/16/21 s ->
#                  "phase train exit 75" + "interrupted" every time (8.3 / 3.5 / 1.9 / 2.0 s after SIGTERM;
#                  a kill during model/data load waits for the load); rerun finishes all 3 runs.
#
# The GPU pod runs the copy inside a code snapshot (cvl-snapshots/<name>/jobs/submitted/).
# SMOKE=1 runs it on CPU with tiny settings (worker-pod test), in runs/smoke-job-train-heads.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/env.sh     # RUNS_DIR points at the main mirror's runs/, shared across snapshots

SMOKE="${SMOKE:-0}"
if [ "$SMOKE" = 1 ]; then
  RUN_ID="smoke-job-train-heads"; DEVICE=cpu; FLAGS=(--smoke)
  DATA_DIR="$RUNS_DIR/smoke-job-collect-main-grid/data"
else
  RUN_ID="train-p0.15-s0-es"; DEVICE=cuda; FLAGS=()   # fixed: a resubmission resumes this dir
  DATA_DIR="$STABLEWM_HOME/pusht/data/main-grid-v1"
fi
RUN_DIR="$RUNS_DIR/$RUN_ID"
mkdir -p "$RUN_DIR"

# Ephemeral venv in this pod's /tmp from the snapshot's requirements.lock.txt (decision 2026-11-13).
t_venv=$(date +%s)
bash scripts/ensure_venv.sh
venv_s=$(( $(date +%s) - t_venv ))
source scripts/env.sh     # now activates $VENV_DIR

NVSMI="$(command -v nvidia-smi || echo /usr/local/nvidia/bin/nvidia-smi)"
{
  echo "=== $(date -Is) start on $(hostname) (SMOKE=$SMOKE)"
  echo "pid1: $(tr '\0' ' ' < /proc/1/cmdline 2>/dev/null || echo unreadable)"
  echo "self: pid=$$ ppid=$PPID pgid=$(awk '{print $5}' /proc/$$/stat) sid=$(awk '{print $6}' /proc/$$/stat)"
  echo "venv: ensure_venv.sh took ${venv_s}s ($(cat "$VENV_DIR/.cvl-stamp"))"
  echo "gpu: $("$NVSMI" --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader 2>&1 || true)"
  echo "git: $(git rev-parse HEAD 2>/dev/null || echo none) dirty=$(git status --porcelain 2>/dev/null | wc -l)"
  echo "data: $DATA_DIR ($(ls "$DATA_DIR/cond-p0.15" 2>/dev/null | grep -c '^chunk_') chunks at p0.15)"
  echo "CVL_NCPU=$CVL_NCPU"
  python -c 'import torch,sys; print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)'
} >> "$RUN_DIR/env.txt" 2>&1

if [ "$SMOKE" != 1 ]; then
  python -c '
import torch
assert torch.cuda.is_available(), "CUDA not available in this pod"
a = torch.randn(256, 256, device="cuda"); b = (a @ a).sum().item()
print("cuda matmul ok:", torch.cuda.get_device_name(0), "cap", torch.cuda.get_device_capability(0), "sum", round(b, 3))
' 2>&1 | tee -a "$RUN_DIR/env.txt"
  n_chunks=$(ls "$DATA_DIR/cond-p0.15" 2>/dev/null | grep -c '^chunk_' || true)
  if [ "$n_chunks" != 40 ]; then
    echo "=== $(date -Is) ABORT: expected 40 chunks in $DATA_DIR/cond-p0.15, found $n_chunks (collection unfinished?)" | tee -a "$RUN_DIR/env.txt"
    exit 1
  fi
fi

# bash does not pass SIGTERM to a foreground child: forward it, so python checkpoints and exits 75.
child=""
term_at=""
trap 'term_at=${term_at:-$(date +%s.%N)}; echo "=== $(date -Is) SIGTERM: forwarding to pid ${child:-none}" >> "$RUN_DIR/env.txt"; [ -n "$child" ] && kill -TERM "$child" 2>/dev/null || true' TERM

failed=()
run_phase() {
  local name="$1"; shift
  echo "=== $(date -Is) phase $name: $*" | tee -a "$RUN_DIR/log.txt"
  set +e
  "$@" > >(trap '' TERM; exec tee -a "$RUN_DIR/log.txt") 2>&1 &
  child=$!
  wait "$child"; local rc=$?
  while kill -0 "$child" 2>/dev/null; do wait "$child"; rc=$?; done
  set -e
  child=""
  local after=""
  [ -n "$term_at" ] && after=" ($(awk -v a="$term_at" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b-a}') s after SIGTERM)"
  echo "=== $(date -Is) phase $name exit $rc$after" | tee -a "$RUN_DIR/log.txt" "$RUN_DIR/env.txt"
  if [ "$rc" = 75 ] || [ "$rc" = 143 ]; then
    echo "=== interrupted in phase $name; resubmit to resume" | tee -a "$RUN_DIR/env.txt"
    exit 75
  fi
  [ "$rc" = 0 ] || failed+=("$name:$rc")
}

run_phase train python -u -m cvar.predictors.train_heads --data-dir "$DATA_DIR" --p 0.15 --heads det,mix,flow \
  --seed 0 --run-root "$RUN_DIR" --device "$DEVICE" ${FLAGS[@]+"${FLAGS[@]}"}

echo "=== $(date -Is) done; failed phases: ${failed[*]:-none}" | tee -a "$RUN_DIR/env.txt"
[ ${#failed[@]} -eq 0 ] || exit 1
