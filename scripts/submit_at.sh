#!/usr/bin/env bash
# Rohan runs this on the laptop (never Claude). Submits one queued GPU job at a given Pacific time,
# then checks that the pod really started; retries on another GPU model if it did not.
#
#   scripts/submit_at.sh HH:MM jobs/queue/<job>.sh [model ...] [--dry-run]
#   e.g.  scripts/submit_at.sh 01:05 jobs/queue/main-s0.sh            (models default: a5000 a30)
#
# 1. checks the shared SSH connection (open it first: ssh dsmlp true)
# 2. waits until HH:MM Pacific (today, or tomorrow if HH:MM has passed), pinging the login node every
#    15 min so the shared connection (ControlPersist) does not expire while idle. The laptop must stay
#    awake (no sleep/hibernate) and the WSL terminal open.
# 3. at HH:MM: deletes Succeeded/Failed cvl-* GPU pods (they hold the 1-GPU quota; decision 2026-11-29),
#    ABORTS if any cvl-* GPU pod is Running or Pending (cvl-worker, the CPU pod, is ignored)
# 4. submits: echo y | CVL_GPU=<model> scripts/submit_job.sh <job>
# 5. 4 min later: kubectl get pod <pod> -o wide (+ events)
#      Running (or already Succeeded)          -> done
#      Pending with OnDemandLeaseDenied        -> out of SU this week: log and stop, no retry
#      anything else (Init/FailedMount, Failed) -> delete the pod, move the job back to jobs/queue/,
#                                                 note it in the ledger row, retry with the next model
#    at most 3 submissions in total (models cycle: a5000, a30, a5000).
# Everything is logged to logs/submit_at-<job>.log (git-ignored: it contains node names).
# --dry-run: checks the connection and lists the pods, runs submit_job.sh --dry-run, does not wait,
# delete or submit.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

usage() { echo "usage: submit_at.sh HH:MM jobs/queue/<job>.sh [model ...] [--dry-run]"; exit 2; }
AT="${1:-}"; JOB_REL="${2:-}"
[[ "$AT" =~ ^([01][0-9]|2[0-3]):[0-5][0-9]$ ]] || usage
[ -n "$JOB_REL" ] || usage
shift 2
DRY=0; MODELS=()
for a in "$@"; do
  if [ "$a" = "--dry-run" ]; then DRY=1; else MODELS+=("$a"); fi
done
[ ${#MODELS[@]} -gt 0 ] || MODELS=(a5000 a30)
MAX_TRIES=3
CHECK_AFTER_S=240

case "$JOB_REL" in jobs/queue/*.sh) ;; *) echo "Job must be jobs/queue/<name>.sh"; exit 1 ;; esac
[ -f "$REPO_ROOT/$JOB_REL" ] || { echo "No such job file: $REPO_ROOT/$JOB_REL"; exit 1; }
BASE="$(basename "$JOB_REL")"; NAME="${BASE%.sh}"
POD="$(echo "cvl-$NAME" | tr '[:upper:]_.' '[:lower:]--' | tr -cd 'a-z0-9-' | cut -c1-50 | sed 's/-*$//')"  # = submit_job.sh
mkdir -p "$REPO_ROOT/logs"
LOG="$REPO_ROOT/logs/submit_at-$NAME.log"
log() { echo "[$(TZ=America/Los_Angeles date '+%Y-%m-%d %H:%M:%S %Z')] $*" | tee -a "$LOG"; }

# name phase, one per line, for cvl-* pods except the CPU worker
gpu_pods() {
  dsmlp_ssh "kubectl get pods -o jsonpath='{range .items[*]}{.metadata.name}{\" \"}{.status.phase}{\"\\n\"}{end}'" \
    | awk -v w="$WORKER_NAME" '$1 ~ /^cvl-/ && $1 != w'
}

log "=== submit_at $AT $JOB_REL models=${MODELS[*]} dry_run=$DRY pod=$POD"
require_connection 2>&1 | tee -a "$LOG"
log "SSH connection OK"
log "cvl-* GPU pods now: $(gpu_pods | tr '\n' ';' || true)"

# seconds until the next HH:MM Pacific
now=$(date +%s)
target=$(TZ=America/Los_Angeles date -d "today $AT" +%s)
[ "$target" -gt "$now" ] || target=$(TZ=America/Los_Angeles date -d "tomorrow $AT" +%s)
log "target $(TZ=America/Los_Angeles date -d "@$target" '+%a %Y-%m-%d %H:%M %Z') (in $(( (target - now) / 60 )) min)"

if [ "$DRY" = 1 ]; then
  "$REPO_ROOT/scripts/submit_job.sh" "$JOB_REL" --dry-run 2>&1 | tee -a "$LOG"
  log "dry run: would wait, clean up finished cvl-* pods, then submit with CVL_GPU=${MODELS[0]} (then ${MODELS[*]:1})"
  exit 0
fi

while :; do
  left=$(( target - $(date +%s) ))
  [ "$left" -le 0 ] && break
  sleep $(( left < 900 ? left : 900 ))
  if [ $(( target - $(date +%s) )) -gt 0 ]; then
    if dsmlp_ssh true >/dev/null 2>&1; then
      log "keepalive ok ($(( (target - $(date +%s)) / 60 )) min to go)"
    else
      log "keepalive FAILED: shared SSH connection lost. Run 'ssh dsmlp true' again; this script keeps waiting and checks again at $AT."
    fi
  fi
done

log "it is $AT: checking the connection and the cvl-* pods"
if ! ssh -O check "$SSH_HOST" >/dev/null 2>&1; then
  log "ABORT: no shared SSH connection at submit time (expired or laptop slept). Nothing submitted."
  exit 1
fi
pods="$(gpu_pods || true)"
log "cvl-* GPU pods: $(echo "$pods" | tr '\n' ';')"
while read -r name phase; do
  [ -n "${name:-}" ] || continue
  case "$phase" in
    Succeeded|Failed)
      log "deleting finished pod $name ($phase): it still holds the GPU quota"
      dsmlp_ssh "kubectl delete pod $name --wait=true" 2>&1 | tee -a "$LOG" ;;
    Running)
      log "ABORT: $name is Running (1 GPU per namespace). Nothing submitted."; exit 1 ;;
    *)
      log "ABORT: $name is $phase (it holds the GPU; if it is stuck in Init, delete it yourself). Nothing submitted."
      exit 1 ;;
  esac
done <<< "$pods"

note_ledger() {  # append a note to the newest ledger row of this pod
  local L="$REPO_ROOT/docs/gpu-ledger.md" n
  [ -f "$L" ] || return 0
  n=$(grep -n "| $POD |" "$L" | tail -1 | cut -d: -f1)
  [ -n "$n" ] && sed -i "${n}s# |\$# $1 |#" "$L"
}

try=0
while [ "$try" -lt "$MAX_TRIES" ]; do
  model="${MODELS[$(( try % ${#MODELS[@]} ))]}"
  try=$(( try + 1 ))
  log "--- try $try/$MAX_TRIES: CVL_GPU=$model"
  if [ ! -f "$REPO_ROOT/$JOB_REL" ]; then
    log "ABORT: $JOB_REL is not in the queue (already submitted?)"; exit 1
  fi
  set +e
  echo y | CVL_GPU="$model" "$REPO_ROOT/scripts/submit_job.sh" "$JOB_REL" 2>&1 | tee -a "$LOG"
  rc=${PIPESTATUS[1]}
  set -e
  if [ "$rc" != 0 ] || [ ! -f "$REPO_ROOT/jobs/submitted/$BASE" ]; then
    log "submit_job.sh failed (exit $rc); trying the next model"
    continue
  fi
  log "submitted; checking the pod in $((CHECK_AFTER_S / 60)) min"
  sleep "$CHECK_AFTER_S"
  st="$(dsmlp_ssh "kubectl get pod $POD -o wide" 2>&1 || true)"
  echo "$st" | tee -a "$LOG"
  phase="$(dsmlp_ssh "kubectl get pod $POD -o jsonpath='{.status.phase}'" 2>/dev/null || true)"
  ev="$(dsmlp_ssh "kubectl describe pod $POD | sed -n '/^Events:/,\$p' | tail -12" 2>/dev/null || true)"
  echo "$ev" >> "$LOG"
  log "phase: ${phase:-unknown}"
  case "$phase" in
    Running|Succeeded)
      log "OK: $POD is $phase on CVL_GPU=$model"
      note_ledger "submit_at: $phase after 4 min (CVL_GPU=$model)."
      exit 0 ;;
  esac
  if echo "$ev" | grep -q "OnDemandLeaseDenied"; then
    log "STOP: OnDemandLeaseDenied = out of SU this week. Not retrying. The pod is left Pending; delete it with: ssh dsmlp kubectl delete pod $POD"
    note_ledger "submit_at: Pending, OnDemandLeaseDenied (out of SU)."
    exit 3
  fi
  log "not running after 4 min (phase ${phase:-unknown}): deleting it and moving the job back to the queue"
  echo "$ev" | grep -E "FailedMount|FailedScheduling|Successfully assigned" | tee -a "$LOG" || true
  dsmlp_ssh "kubectl delete pod $POD --wait=true" 2>&1 | tee -a "$LOG" || true
  mv "$REPO_ROOT/jobs/submitted/$BASE" "$REPO_ROOT/$JOB_REL"
  note_ledger "submit_at: NOT RUNNING after 4 min (phase ${phase:-unknown}, CVL_GPU=$model); deleted, retried."
done
log "GAVE UP after $MAX_TRIES submissions; the job is back in jobs/queue/. Nothing is running."
exit 1
