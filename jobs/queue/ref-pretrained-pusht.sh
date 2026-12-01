#!/usr/bin/env bash
# JOB-META class=medium est_hours=1.0 run=main-ref-pretrained-pusht desc="Pretrained-LeWM reference row of the main grid: our pairs 100-199 x p 0/0.05/0.15 (medium) x eval seeds 0,1 (600 ep)"
#
# Prepared by Claude Code on 2026-11-14; code at commit 2868aa1 (this script is committed right after).
# Submit this weekend (the week's SU expire Mon Nov 16 00:00 Pacific), off-peak if possible, AFTER the
# eviction test has ended (1 GPU per namespace). Independent of the collection hold.
#
# REQUEUED 2026-11-30 evening: the 2026-11-29 14:17 submission left no run dir (runs/main-ref-pretrained-pusht
# absent on 2026-11-30), so nothing to resume; it starts fresh. Rohan submits it with CVL_GPU=a5000 after
# deleting the training pod. Re-smoked at the requeue commit (results below the original ones). On an
# A5000 the det plan call is ~1.15x faster than the A30 numbers below (results/phase0/su_plan.md), so
# the estimate below is conservative.
#
# REQUEUED AGAIN 2026-11-30 ~20:40: the 18:15 run (A5000) stalled at 426/600 episodes when ~/private hit
# its quota (env.txt has no "done" line; the pod was gone by 20:30). Rohan freed ~6.5 GB. The
# resubmission resumes runs/main-ref-pretrained-pusht (174 episodes left, ~10 min + venv). First job
# of tonight's chain: scripts/submit_at.sh 01:05 ref -> main-s0 -> ablate-p015 -> main-s1-lite.
#
# What: cvar/eval/closed_loop.py --phase reference = the main-grid protocol (decision 2026-11-14
# "Main-grid eval protocol") applied to the pretrained LeWM: pairs 100-199 of our seed-0 set,
# conditions p0 / p0.05-medium / p0.15-medium, eval seeds 0 and 1 (seed k = base seed of the kick seeds
# and the CEM seeds; within a seed every condition sees the same kicks and CEM noise). Upstream CEM
# settings, 25-step replan. S = 1, so this row is reported in the mean, mean+std and CVaR columns.
# Resumable per (condition, seed, pair); SIGTERM stops between episodes (exit 75); resubmit resumes.
#
# SU ESTIMATE (medium: 1 SU/GPU-h peak, 0.5 off-peak 1 AM-4 PM Pacific), from smoke-eval-pusht (A30;
# results/phase0/su_plan.md): plan call 1.21 s; plan calls per episode 1.28 / 1.34 / 1.54 at
# p = 0 / 0.05 / 0.15; 0.14 s per episode outside planning:
#   600 episodes = 0.31 GPU-h (0.43 if every episode replanned twice) + venv 185 s + pod start ~1.5 min
#   + 100 start/goal renders on CPU (~10 s); x1.25 buffer => ~0.48 h -> ~0.24 SU off-peak / ~0.48 SU peak.
#   est_hours 1.0 for headroom (billing is for time used).
#
# CPU smoke test:  SMOKE=1 bash jobs/queue/ref-pretrained-pusht.sh  (worker; CEM 30x3x10, pairs 100-101,
#                  2 seeds x 3 conditions = 12 episodes) -> exit 0 in 29 s;
#                  12 episodes, kicks identical across conditions within a seed; 57/57 pytest.
# Resume test:     SMOKE=1 timeout --foreground -s TERM 18 bash ... -> python stopped 0.4 s after SIGTERM,
#                  phase exit 75 at 3.1 s, 6/12 logged, no stray process; rerun did the other 6, no duplicates.
# Re-smoke 2026-11-30 (requeue commit, worker): SMOKE=1 -> exit 0 in 27 s, 12 episodes logged; full pytest
#                  71 passed.
# After it ends: sync.sh pull, report-results on runs/main-ref-pretrained-pusht/reference (pooled over
# seeds, CI by bootstrap over pairs, spec section 5), kick rates per cell.
#
# The GPU pod runs the copy inside a code snapshot (cvl-snapshots/<name>/jobs/submitted/).
# SMOKE=1 runs it on CPU with tiny settings (worker-pod test), in runs/smoke-job-ref-pretrained.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/env.sh     # RUNS_DIR points at the main mirror's runs/, shared across snapshots

SMOKE="${SMOKE:-0}"
if [ "$SMOKE" = 1 ]; then
  RUN_ID="smoke-job-ref-pretrained"; DEVICE=cpu; FLAGS=(--smoke)
else
  RUN_ID="main-ref-pretrained-pusht"; DEVICE=cuda; FLAGS=()   # fixed: a resubmission resumes this dir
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

run_phase reference python -u -m cvar.eval.closed_loop --phase reference --run-dir "$RUN_DIR" --device "$DEVICE" --resume auto \
  --pairs 100 --pair-offset 100 --seeds 0 1 ${FLAGS[@]+"${FLAGS[@]}"}

echo "=== $(date -Is) done; failed phases: ${failed[*]:-none}" | tee -a "$RUN_DIR/env.txt"
[ ${#failed[@]} -eq 0 ] || exit 1
