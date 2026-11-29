#!/usr/bin/env bash
# JOB-META class=medium est_hours=4.5 desc="Train det, mix, flow heads at p = 0.15, seed 0 (3 runs, 100 epochs each); logs per-step time = the training-time measurement"
#
# Prepared by Claude Code on 2026-11-29 (code at the commit that adds this script).
# SUBMIT ONLY AFTER collect-main-grid has finished (1 GPU per namespace; needs its cond-p0.15 data).
# Decisions: 2026-11-29 "Replan to Dec 10" (first training job = seed 0, all three heads at p = 0.15;
# no separate timing job) and "Trunk boundary approved" (pretrained trunk incl. pred_proj; det W = I;
# mixture I + N(0, 0.0065^2), logits 0; train()/eval() identical for all heads).
#
# What: python -m cvar.predictors.train_heads on $STABLEWM_HOME/pusht/data/main-grid-v1/cond-p0.15,
# heads det -> mix -> flow, one run each (runs/train-p0.15-s0/<head>-p0.15-s0/). Upstream's recipe:
# AdamW 5e-5, wd 1e-3, batch 128, clip 1.0, bf16 autocast, 100 epochs; cond-p0.15 has 438,462 windows
# (416,763 train, 21,699 val) -> 3,255 steps/epoch, 325,500 steps per run; same data order for every head. metrics.jsonl logs GPU-synchronized seconds per step every
# 100 steps; done.json has the median step time and a planning-shaped rollout timing
# (N = 300 x S; S = 1 det, 8 mix/flow; flow 4 Euler steps), which re-sizes the other 6 runs and the
# main grid (rerun cvar/eval/su_plan.py with the measured numbers).
# Resume: wall-clock checkpoints every 15 min; SIGTERM or a termination warning -> checkpoint, exit 75;
# a resubmission resumes the unfinished run and skips finished ones (done.json).
#
# SU ESTIMATE (medium: 1 SU/GPU-h peak, 0.5 off-peak 1 AM-4 PM Pacific). Training time is NOT
# measured yet: results/phase0/su_plan.md extrapolates 0.68 GPU-h per det/mix run and 0.75 per flow
# run (50 us per window from inference timings) -> 2.11 GPU-h for the 3 runs, 4.22 pessimistic (2x).
#   + venv ~3 min + data load + model load ~2 min; x1.25 buffer
#   => expected ~2.7 GPU-h -> 1.4 SU off-peak / 2.7 SU peak; pessimistic ~5.3 GPU-h -> 2.7 / 5.3 SU.
#   su_plan's 0.68 GPU-h per run = 7.5 ms/step x 325,500 steps. est_hours 4.5 (pod limit ~5.8 h).
#   Watch the first step-time lines: run hours = step_time_s x 325,500 / 3600 (flow a bit slower).
#   If one run projects past ~2 h (> 22 ms/step), stop and re-plan.
#
# CPU smoke test:  SMOKE=1 bash jobs/queue/train-heads-p015-s0.sh   (worker; collect smoke data, 3 heads x
#                  <= 40 steps, batch 16) -> exit 0 in 26 s, 3 x done.json. Also on the real cond-p0.15 data
#                  (--smoke --max-steps 10): exit 0, 438,462 windows, params 11,777,390 / 12,038,326 / 12,567,854.
#                  tests/test_heads.py 9 passed; step0_check PASS (det at step 0 = pretrained, MSE 1.592435).
# Resume test:     tests/train_heads_resume.sh. Bit-exact: SIGTERM after mix step 9 -> checkpoint 0.4 s later,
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
  RUN_ID="smoke-job-train-heads"; DEVICE=cpu; FLAGS=(--smoke --max-steps 40)
  DATA_DIR="$RUNS_DIR/smoke-job-collect-main-grid/data"
else
  RUN_ID="train-p0.15-s0"; DEVICE=cuda; FLAGS=()   # fixed: a resubmission resumes this dir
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
