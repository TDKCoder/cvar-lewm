#!/usr/bin/env bash
# JOB-META class=medium est_hours=4.0 desc="Train flow p0.15 (rerun) + det/mix/flow at p0 and p0.05, seed 0; <= 40 epochs, early stop patience 3, best-val weights"
#
# SUPERSEDED 2026-11-30 night by jobs/queue/main-s0.sh (decision "Replan to Thu Dec 3"): never submitted.
#
# Prepared by Claude Code on 2026-11-30 (code at the commit that adds this script). For Tue Dec 1
# OFF-PEAK (1 AM-4 PM Pacific). Decision 2026-11-30 "Epoch cap 40 for all heads".
#
# What: python -m cvar.predictors.train_heads, three phases, all in run root runs/train-s0-cap40/:
#   1. p0.15: flow only (rerun under the 40-epoch cap; at the 20-epoch cap it was still improving
#      ~1%/epoch). det and mix at p0.15 are final in runs/train-p0.15-s0-es (stopped by patience at
#      epochs 5 and 9, so the new cap would not change them).
#   2. p0:    det, mix, flow
#   3. p0.05: det, mix, flow
# Recipe (trainer defaults): AdamW 5e-5, wd 1e-3, batch 128, clip 1.0, bf16; <= 40 epochs, val every
# epoch with fixed draws, early stop after 3 epochs without a new best val_loss; final.pt = best-val
# epoch's weights; "CHOSEN epoch" per head in the log and done.json. Same data order for every head.
# A run that ends at the cap keeps ckpt/ (full state with optimizer) and best.pt for --extend.
# Each cond-p* has 40 chunks (checked on the worker 2026-11-30; the job aborts otherwise).
# Run dirs: <head>-p<p>-s0 (det-p0-s0, ..., flow-p0.15-s0). Resubmission resumes the unfinished run
# and skips finished ones.
#
# SU ESTIMATE (medium: 1 SU/GPU-h peak, 0.5 off-peak 1 AM-4 PM Pacific). Measured on an A5000 at
# p0.15 (train-p0.15-s0-es): det 15.7, mix 16.1, flow ~17.4-20 ms/step; 3,255 steps per epoch
# (p0 and p0.05 assumed the same size, +-10%) + ~5 s validation per epoch.
#   flow, 40 epochs (assume it runs to the cap):  40 x 3,255 x 19 ms + 40 x 5 s = 45 min, x3 = 2.25 h
#   det ~5 epochs (p0.15: chosen 2, stopped after 5):  4.5 min, x2 = 0.15 h
#   mix ~9 epochs (p0.15: chosen 6, stopped after 9): 8.5 min, x2 = 0.28 h
#   + per phase: venv ~3 min (first phase), data + model load ~2 min; rollout timing ~1 min per run
#   => ~2.9 h; x1.25 buffer => expected ~3.6 GPU-h -> ~1.8 SU off-peak / 3.6 SU peak.
#   Worst case (det and mix also run all 40 epochs): +2.4 h -> ~5.3 h, x1.25 6.6 h, past the pod's
#   runtime limit: the pod is cut, the job checkpoints (exit 75), and a resubmission finishes it.
#   Submit early in the off-peak window: started at 8 AM it ends ~11:40 (expected), well before 16:00.
#   est_hours 4.0.
#
# CPU tests (worker, 2026-11-30, tests/train_heads_cap40.sh, log runs/_bg/smoke-cap40.log):
#   1. SMOKE=1 job: exit 0; 7 runs with done.json (flow p0.15; det/mix/flow at p0, p0.05), all stopped by
#      patience on the smoke val -> no ckpt/ or best.pt left; "CHOSEN" lines collected in env.txt.
#   2. --extend, bit-exact (fake val, never stops): --epochs 3 ends at the cap and keeps ckpt/ + best.pt;
#      rerun without --extend skips; --epochs 6 --extend continues; final weights identical to a straight
#      6-epoch run (det and flow), chosen epoch 6, done_e3.json + final_e3.pt kept. EXTEND_BITEXACT PASS.
#   3. Job-level SIGTERM at 15 s landed after phase p0.15 ended (exit 0, 2.7 s after SIGTERM): the job
#      did not start phase p0 ("interrupted before phase p0; resubmit to resume"); rerun skipped flow
#      p0.15 and finished the other 6 runs, exit 0. The mid-phase path (python checkpoints, exit 75) is
#      the same run_phase as train-heads-p015-s0's, tested there.
#   Full pytest on the worker: 71 passed.
#
# The GPU pod runs the copy inside a code snapshot (cvl-snapshots/<name>/jobs/submitted/).
# SMOKE=1 runs it on CPU with tiny settings (worker-pod test), in runs/smoke-job-train-cap40.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/env.sh     # RUNS_DIR points at the main mirror's runs/, shared across snapshots

SMOKE="${SMOKE:-0}"
if [ "$SMOKE" = 1 ]; then
  RUN_ID="smoke-job-train-cap40"; DEVICE=cpu; FLAGS=(--smoke)
  DATA_DIR="$RUNS_DIR/smoke-job-collect-main-grid/data"
else
  RUN_ID="train-s0-cap40"; DEVICE=cuda; FLAGS=()   # fixed: a resubmission resumes this dir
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
  for p in 0 0.05 0.15; do
    echo "data: $DATA_DIR ($(ls "$DATA_DIR/cond-p$p" 2>/dev/null | grep -c '^chunk_') chunks at p$p)"
  done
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
  for p in 0 0.05 0.15; do
    n_chunks=$(ls "$DATA_DIR/cond-p$p" 2>/dev/null | grep -c '^chunk_' || true)
    if [ "$n_chunks" != 40 ]; then
      echo "=== $(date -Is) ABORT: expected 40 chunks in $DATA_DIR/cond-p$p, found $n_chunks" | tee -a "$RUN_DIR/env.txt"
      exit 1
    fi
  done
fi

# bash does not pass SIGTERM to a foreground child: forward it, so python checkpoints and exits 75.
child=""
term_at=""
trap 'term_at=${term_at:-$(date +%s.%N)}; echo "=== $(date -Is) SIGTERM: forwarding to pid ${child:-none}" >> "$RUN_DIR/env.txt"; [ -n "$child" ] && kill -TERM "$child" 2>/dev/null || true' TERM

failed=()
run_phase() {
  local name="$1"; shift
  if [ -n "$term_at" ]; then  # SIGTERM arrived between phases: do not start the next one
    echo "=== interrupted before phase $name; resubmit to resume" | tee -a "$RUN_DIR/env.txt"
    exit 75
  fi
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

train() {  # train <p> <heads>
  run_phase "p$1" python -u -m cvar.predictors.train_heads --data-dir "$DATA_DIR" --p "$1" --heads "$2" \
    --seed 0 --run-root "$RUN_DIR" --device "$DEVICE" ${FLAGS[@]+"${FLAGS[@]}"}
}
train 0.15 flow
train 0 det,mix,flow
train 0.05 det,mix,flow

grep -h "CHOSEN" "$RUN_DIR/log.txt" | tee -a "$RUN_DIR/env.txt" || true
echo "=== $(date -Is) done; failed phases: ${failed[*]:-none}" | tee -a "$RUN_DIR/env.txt"
[ ${#failed[@]} -eq 0 ] || exit 1
