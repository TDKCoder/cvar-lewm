#!/usr/bin/env bash
# JOB-META class=medium est_hours=1.5 desc="Collect + encode the 3 main-grid conditions (p 0/0.05/0.15, medium kicks): 4 collector processes -> GPU encoder"
#
# Prepared by Claude Code on 2026-11-13; code at commit 90ce498 (this script is committed right after).
# SUBMIT ONLY AFTER (a) evict-test-eval-pusht has ended (1 GPU per namespace), (b) its pairs 50-99
# replication picks medium too (decision 2026-11-13 "Kick-size decision data"), and (c) ON HOLD until
# Rohan reports the ~/private quota (Rohan, 2026-11-14). Otherwise wait.
#
# What: cvar/data/collect.py. Per condition p in {0, 0.05, 0.15} (medium kicks, physics off), the same
# 4,000 episodes (paired across p): 1,500 expert replays, 1,500 replays with action noise sigma 0.2 x
# expert action std, 1,000 near-block weak-policy episodes; source episodes exclude every eval pair's
# episode. CVL_NCPU worker processes step + render 224 px; the main process encodes each episode on
# the GPU (fp32) and stores fp16 latents; 20% of episodes keep their frames (zlib). Chunks of 100
# episodes, atomic, conditions interleaved; a rerun skips finished chunks; SIGTERM stops after the
# current episode (exit 75; the unfinished chunk is seeded and redone identically).
#
# Plan (python -m cvar.data.collect --plan-only): 4,000 episodes, 494,462 steps, 498,462 latents and
# 100,062 kept frames per condition; 1,483,386 steps in all.
#
# DISK FOOTPRINT (written to $STABLEWM_HOME/pusht/data/main-grid-v1 on ~/private):
#   per condition: latents 498,462 x 384 B = 191 MB; state/action/kick/flags 498,462 x 61 B = 30 MB;
#   frames 100,062 x ~2,138 B (zlib, results/phase0/data_probe.json) = 214 MB  ->  ~0.44 GB
#   total ~1.31 GB (estimate 1,307,244,438 B). ~/private holds 22 GB now (du -sh, 2026-11-13);
#   the quota is unknown. Nothing large in /tmp beyond the venv (8.3 GB) + uv cache (8.3 GB).
#
# SU ESTIMATE (medium: 1 SU/GPU-h peak, 0.5 off-peak 1 AM-4 PM Pacific), from smoke-eval-pusht (A30,
# results/phase0/gpu_timing.json): 4 env+render processes 1,345 steps/s; GPU encode 1,883 frames/s.
#   overlapped (workers run ahead of the encoder): 1,483,386 / 1,345 = 1,103 s = 0.31 h
#   if encode does not overlap at all: 1 / (1/1,345 + 1/1,883) = 785 steps/s -> 1,890 s = 0.52 h
#   + venv 185 s + model load + pod start ~1.5 min = ~0.08 h; x1.25 buffer
#   => 0.49-0.75 h -> ~0.25-0.38 SU off-peak / ~0.5-0.75 SU peak. est_hours 1.5 for headroom.
#   (The main process shares the 4 CPUs with the 4 workers; the real rate is logged per chunk.)
#
# CPU smoke test:  SMOKE=1 bash jobs/queue/collect-main-grid.sh   (worker, 12 episodes x <= 30 steps per
#                  condition, chunks of 4) -> exit 0 in 48 s; 9 chunks; fp16 ratio <= 9e-6; 56/56 pytest
#                  (tests/test_collect.py: pairing across p, no excluded episode, replay tracks the
#                  expert, frames decode to the stored latents, a deleted chunk is redone byte-identical).
# Resume test:     SMOKE=1 timeout --foreground -s TERM 30 bash ... -> 4/9 chunks saved, python stopped
#                  0.2 s after SIGTERM, phase exit 75 at 1.9 s, no stray workers; rerun did the 5 missing.
# After it ends: verify in the worker (free): chunk counts, pairing, kick rates, fp16 ratio, du.
#
# The GPU pod runs the copy inside a code snapshot (cvl-snapshots/<name>/jobs/submitted/).
# SMOKE=1 runs it on CPU with tiny settings (worker-pod test), in runs/smoke-job-collect-main-grid.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/env.sh     # RUNS_DIR points at the main mirror's runs/, shared across snapshots

SMOKE="${SMOKE:-0}"
if [ "$SMOKE" = 1 ]; then
  RUN_ID="smoke-job-collect-main-grid"; DEVICE=cpu; FLAGS=(--smoke)
else
  RUN_ID="data-collect-main-grid-v1"; DEVICE=cuda; FLAGS=()   # fixed: a resubmission resumes this dir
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
  # Signal path (decision 2026-11-13): an eviction's SIGTERM goes to PID 1 (tini), which signals its
  # child; the job script must be that child (pid 1's child, ppid 1) for its TERM trap to run.
  echo "pid1: $(tr '\0' ' ' < /proc/1/cmdline 2>/dev/null || echo unreadable)"
  echo "self: pid=$$ ppid=$PPID pgid=$(awk '{print $5}' /proc/$$/stat) sid=$(awk '{print $6}' /proc/$$/stat)"
  echo "venv: ensure_venv.sh took ${venv_s}s ($(cat "$VENV_DIR/.cvl-stamp"))"
  echo "gpu: $("$NVSMI" --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader 2>&1 || true)"
  "$NVSMI" 2>&1 || true
  echo "git: $(git rev-parse HEAD 2>/dev/null || echo none) dirty=$(git status --porcelain 2>/dev/null | wc -l)"
  echo "CVL_NCPU=$CVL_NCPU"
  python -c 'import torch,sys; print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)'
} >> "$RUN_DIR/env.txt" 2>&1

if [ "$SMOKE" != 1 ]; then
  # Refuse to burn GPU time if CUDA isn't visible, and fail fast on an arch mismatch (e.g. a GPU
  # newer than the wheel's kernels): a real kernel launch, not just is_available().
  python -c '
import torch
assert torch.cuda.is_available(), "CUDA not available in this pod"
a = torch.randn(256, 256, device="cuda"); b = (a @ a).sum().item()
print("cuda matmul ok:", torch.cuda.get_device_name(0), "cap", torch.cuda.get_device_capability(0), "sum", round(b, 3))
' 2>&1 | tee -a "$RUN_DIR/env.txt"
fi

# bash does not pass SIGTERM to a foreground child: forward it, so python's InterruptGuard stops
# cleanly between episodes (exit 75) within the 600 s eviction grace period.
child=""
term_at=""   # epoch seconds when the job script got TERM; the phase exit logs the margin vs the grace period
trap 'term_at=${term_at:-$(date +%s.%N)}; echo "=== $(date -Is) SIGTERM: forwarding to pid ${child:-none}" >> "$RUN_DIR/env.txt"; [ -n "$child" ] && kill -TERM "$child" 2>/dev/null || true' TERM

failed=()
run_phase() {
  local name="$1"; shift
  echo "=== $(date -Is) phase $name: $*" | tee -a "$RUN_DIR/log.txt"
  set +e
  # tee ignores TERM (inherited across exec), so the log pipe outlives a group-wide TERM and python's
  # handler can still print; otherwise python dies on a broken pipe with exit 1 (seen in the resume test).
  "$@" > >(trap '' TERM; exec tee -a "$RUN_DIR/log.txt") 2>&1 &
  child=$!
  wait "$child"; local rc=$?
  while kill -0 "$child" 2>/dev/null; do wait "$child"; rc=$?; done   # wait returned early on a trapped TERM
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

# Data goes to the store on ~/private (outside runs/); the smoke run keeps it under runs/.
if [ "$SMOKE" = 1 ]; then DATA_DIR="$RUN_DIR/data"; else DATA_DIR="$STABLEWM_HOME/pusht/data/main-grid-v1"; fi
echo "data dir: $DATA_DIR" | tee -a "$RUN_DIR/env.txt"
run_phase collect python -u -m cvar.data.collect --out-dir "$DATA_DIR" --device "$DEVICE" --resume auto ${FLAGS[@]+"${FLAGS[@]}"}
du -sh "$DATA_DIR" 2>&1 | tee -a "$RUN_DIR/env.txt"

echo "=== $(date -Is) done; failed phases: ${failed[*]:-none}" | tee -a "$RUN_DIR/env.txt"
[ ${#failed[@]} -eq 0 ] || exit 1
