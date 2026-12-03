# Shared body of the main-grid GPU jobs (jobs/queue/main-s0.sh, main-s1.sh, main-s1-lite.sh,
# ablate-p015.sh). A job script sets the variables below, then sources this file from the repo root.
# Plan: decision 2026-11-30 "Replan to Thu Dec 3".
#
#   RUN_ID       run dir under $RUNS_DIR (fixed per job: a resubmission resumes it)
#   SEED         training seed = eval seed (kick seeds and CEM seeds use it as base seed)
#   PS           conditions in order of importance, e.g. "0.15 0 0.05"
#   TRAIN        1: train the heads before evaluating them; 0: evaluate existing weights only
#   SKIP_TRAIN   "<head>-p<p> ..." final weights taken from REUSE_RUN instead of training
#   REUSE_RUN    run name under $RUNS_DIR holding those finished runs (<head>-p<p>-s<seed>/final.pt)
#   CKPT_RUN     TRAIN=0: job run name under $RUNS_DIR whose train/ holds the weights
#   EVAL_HEADS   heads to evaluate per p, in order (default "det flow mix")
#   CELLS_STOCH  cells of mix and flow (default "mean,mean+std,cvar:0.25"); det always runs "mean"
#   CELLS_<head> per-head override, e.g. CELLS_flow="mean@n1,cvar:0.25@n1"
#   EVAL_ARGS    extra closed_loop arguments, e.g. "--pair-offset 300 --pairs 100" (default none: pairs 100-199)
#   SEEDS        optional "0 1": evaluate these training seeds in one job, same run dir. The job script then defines
#                seed_config() { case $1 in 0) CKPT_RUN=... SKIP_TRAIN=... REUSE_RUN=... ;; ... }, called per seed.
#                Needs TRAIN=0. Unset (the old jobs): one seed, SEED, exactly as before.
#
# Phases (each its own process): for each p in PS: train flow,det,mix at p (one process: data loaded
# once; finished runs are skipped), then eval det, flow, mix at p, all cells of a head in one process
# (pair-major, cells innermost). Every phase resumes: training from its checkpoints / done.json,
# eval from <run>/grid/episodes.jsonl (one line per finished episode). SIGTERM -> the running python
# checkpoints or stops between episodes, exit 75; the job exits 75 and does not start another phase.
# A failed phase (rc not 0/75) is recorded and the job goes on; an eval whose weights are missing is
# recorded as failed and skipped. Finished cells are never touched again.

set -euo pipefail
: "${RUN_ID:?}" "${SEED:?}" "${PS:?}" "${TRAIN:?}"
SKIP_TRAIN="${SKIP_TRAIN:-}"; REUSE_RUN="${REUSE_RUN:-}"; CKPT_RUN="${CKPT_RUN:-}"
EVAL_HEADS="${EVAL_HEADS:-det flow mix}"; CELLS_STOCH="${CELLS_STOCH:-mean,mean+std,cvar:0.25}"

source scripts/env.sh     # RUNS_DIR points at the main mirror's runs/, shared across snapshots
SMOKE="${SMOKE:-0}"
if [ "$SMOKE" = 1 ]; then
  RUN_ID="smoke-job-$RUN_ID"; DEVICE=cpu; FLAGS=(--smoke)
  DATA_DIR="$RUNS_DIR/smoke-job-collect-main-grid/data"
  [ -n "$REUSE_RUN" ] && REUSE_RUN="smoke-job-main-reuse"   # smoke: tests/main_jobs_smoke.sh fills it
  [ -n "$CKPT_RUN" ] && CKPT_RUN="smoke-job-$CKPT_RUN"
else
  DEVICE=cuda; FLAGS=()
  DATA_DIR="$STABLEWM_HOME/pusht/data/main-grid-v1"
fi
RUN_DIR="$RUNS_DIR/$RUN_ID"
TRAIN_ROOT="$RUN_DIR/train"
CKPT_ROOT="$TRAIN_ROOT"
[ -n "$CKPT_RUN" ] && CKPT_ROOT="$RUNS_DIR/$CKPT_RUN/train"
REUSE_DIR=""
[ -n "$REUSE_RUN" ] && REUSE_DIR="$RUNS_DIR/$REUSE_RUN"
mkdir -p "$RUN_DIR"

# Ephemeral venv in this pod's /tmp from the snapshot's requirements.lock.txt (decision 2026-11-13).
t_venv=$(date +%s)
bash scripts/ensure_venv.sh
venv_s=$(( $(date +%s) - t_venv ))
source scripts/env.sh     # now activates $VENV_DIR

NVSMI="$(command -v nvidia-smi || echo /usr/local/nvidia/bin/nvidia-smi)"
{
  echo "=== $(date -Is) start on $(hostname) (SMOKE=$SMOKE) RUN_ID=$RUN_ID SEED=$SEED PS='$PS' TRAIN=$TRAIN"
  echo "pid1: $(tr '\0' ' ' < /proc/1/cmdline 2>/dev/null || echo unreadable)"
  echo "self: pid=$$ ppid=$PPID pgid=$(awk '{print $5}' /proc/$$/stat) sid=$(awk '{print $6}' /proc/$$/stat)"
  echo "venv: ensure_venv.sh took ${venv_s}s ($(cat "$VENV_DIR/.cvl-stamp"))"
  echo "gpu: $("$NVSMI" --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader 2>&1 || true)"
  echo "git: $(git rev-parse HEAD 2>/dev/null || echo none) dirty=$(git status --porcelain 2>/dev/null | wc -l)"
  for p in $PS; do echo "data: $DATA_DIR ($(ls "$DATA_DIR/cond-p$p" 2>/dev/null | grep -c '^chunk_') chunks at p$p)"; done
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
  # ~/private quota (about 25 GB) ran out on 2026-11-30: a job that can't write dies mid-run. Probe 1.5 GB.
  if ! dd if=/dev/zero of="$RUN_DIR/.quota_probe" bs=1M count="${QUOTA_PROBE_MB:-1500}" status=none 2>>"$RUN_DIR/env.txt"; then
    rm -f "$RUN_DIR/.quota_probe"
    echo "=== $(date -Is) ABORT: cannot write ${QUOTA_PROBE_MB:-1500} MB under $RUN_DIR (disk quota?); free space in ~/private" \
      | tee -a "$RUN_DIR/env.txt"
    exit 1
  fi
  rm -f "$RUN_DIR/.quota_probe"
  echo "=== $(date -Is) quota probe: ${QUOTA_PROBE_MB:-1500} MB written and removed" | tee -a "$RUN_DIR/env.txt"
  if [ "$TRAIN" = 1 ]; then
    for p in $PS; do
      n_chunks=$(ls "$DATA_DIR/cond-p$p" 2>/dev/null | grep -c '^chunk_' || true)
      if [ "$n_chunks" != 40 ]; then
        echo "=== $(date -Is) ABORT: expected 40 chunks in $DATA_DIR/cond-p$p, found $n_chunks" | tee -a "$RUN_DIR/env.txt"
        exit 1
      fi
    done
  fi
fi

# bash does not pass SIGTERM to a foreground child: forward it, so python checkpoints and exits 75.
child=""
term_at=""
trap 'term_at=${term_at:-$(date +%s.%N)}; echo "=== $(date -Is) SIGTERM: forwarding to pid ${child:-none}" >> "$RUN_DIR/env.txt"; [ -n "$child" ] && kill -TERM "$child" 2>/dev/null || true' TERM

failed=()
run_phase() {
  local name="$1"; shift
  if [ -n "$term_at" ]; then  # SIGTERM arrived between phases: do not start another one
    echo "=== interrupted before phase $name; resubmit to resume" | tee -a "$RUN_DIR/env.txt"
    exit 75
  fi
  echo "=== $(date -Is) phase $name: $*" | tee -a "$RUN_DIR/log.txt" "$RUN_DIR/env.txt"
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

use_seed() {  # use_seed <s>: switch SEED and the weight dirs (SEEDS jobs only; smoke names as at the top of this file)
  SEED="$1"; SKIP_TRAIN=""; REUSE_RUN=""; CKPT_RUN=""
  seed_config "$1"
  if [ "$SMOKE" = 1 ]; then
    [ -n "$REUSE_RUN" ] && REUSE_RUN="smoke-job-main-reuse"
    [ -n "$CKPT_RUN" ] && CKPT_RUN="smoke-job-$CKPT_RUN"
  fi
  CKPT_ROOT="$TRAIN_ROOT"; [ -z "$CKPT_RUN" ] || CKPT_ROOT="$RUNS_DIR/$CKPT_RUN/train"
  REUSE_DIR=""; [ -z "$REUSE_RUN" ] || REUSE_DIR="$RUNS_DIR/$REUSE_RUN"
}

ckpt_of() {  # ckpt_of <head> <p> -> path of the final weights to evaluate ("" if none)
  local run="$1-p$2-s$SEED"
  if [[ " $SKIP_TRAIN " == *" $1-p$2 "* ]]; then
    echo "$REUSE_DIR/$run/final.pt"
  else
    echo "$CKPT_ROOT/$run/final.pt"
  fi
}

train_p() {  # train_p <p>: flow, det, mix at p, minus SKIP_TRAIN; finished runs are skipped by train_heads
  local p="$1" heads=()
  for h in flow det mix; do [[ " $SKIP_TRAIN " == *" $h-p$p "* ]] || heads+=("$h"); done
  [ ${#heads[@]} -gt 0 ] || return 0
  local joined
  joined="$(IFS=,; echo "${heads[*]}")"
  run_phase "train-p$p" python -u -m cvar.predictors.train_heads --data-dir "$DATA_DIR" --p "$p" \
    --heads "$joined" --seed "$SEED" --run-root "$TRAIN_ROOT" --device "$DEVICE" ${FLAGS[@]+"${FLAGS[@]}"}
}

cond_of() { [ "$1" = 0 ] && echo p0 || echo "p$1-medium"; }

eval_p() {  # eval_p <p> <head>
  local p="$1" head="$2" ck cells var
  ck="$(ckpt_of "$head" "$p")"
  var="CELLS_$head"; cells="${!var:-}"
  [ -n "$cells" ] || { [ "$head" = det ] && cells=mean || cells="$CELLS_STOCH"; }
  if [ ! -f "$ck" ]; then
    echo "=== $(date -Is) SKIP eval-p$p-$head: no weights at $ck" | tee -a "$RUN_DIR/log.txt" "$RUN_DIR/env.txt"
    failed+=("eval-p$p-$head${SEEDS:+-s$SEED}:no-weights")
    return 0
  fi
  run_phase "eval-p$p-$head${SEEDS:+-s$SEED}" python -u -m cvar.eval.closed_loop --phase grid --run-dir "$RUN_DIR" \
    --head "$head" --ckpt "$ck" --conditions "$(cond_of "$p")" --seeds "$SEED" --cells "$cells" \
    ${EVAL_ARGS:-} --device "$DEVICE" ${FLAGS[@]+"${FLAGS[@]}"}
}

if [ -n "${SEEDS:-}" ]; then
  [ "$TRAIN" = 0 ] || { echo "SEEDS needs TRAIN=0"; exit 1; }
  for s in $SEEDS; do
    use_seed "$s"
    for p in $PS; do for h in $EVAL_HEADS; do eval_p "$p" "$h"; done; done
  done
else
  for p in $PS; do
    [ "$TRAIN" = 1 ] && train_p "$p"
    for h in $EVAL_HEADS; do eval_p "$p" "$h"; done
  done
fi

grep -h "CHOSEN" "$RUN_DIR/log.txt" 2>/dev/null | tee -a "$RUN_DIR/env.txt" || true
echo "=== $(date -Is) episodes logged: $(wc -l < "$RUN_DIR/grid/episodes.jsonl" 2>/dev/null || echo 0)" | tee -a "$RUN_DIR/env.txt"
echo "=== $(date -Is) done; failed phases: ${failed[*]:-none}" | tee -a "$RUN_DIR/env.txt"
[ ${#failed[@]} -eq 0 ] || exit 1
