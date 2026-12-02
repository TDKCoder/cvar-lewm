#!/usr/bin/env bash
# Rohan runs this on the laptop (never Claude). Submits a CHAIN of queued GPU jobs: the first one at a
# given Pacific time, each next one as soon as the previous pod has ended cleanly. Checks that every pod
# really started, and retries on another GPU model if it did not.
#
#   scripts/submit_at.sh HH:MM|now jobs/queue/<job1>.sh [jobs/queue/<job2>.sh ...] [model ...]
#                        [--last-start HH:MM] [--dry-run]
#   e.g.  scripts/submit_at.sh 01:05 jobs/queue/ref-pretrained-pusht.sh jobs/queue/main-s0.sh \
#             jobs/queue/ablate-p015.sh jobs/queue/main-s1-lite.sh
#   models default: a5000 a30. --last-start default 12:00.
#   Every job needs run=<RUN_ID> in its "# JOB-META" line: its status file is runs/<RUN_ID>/env.txt.
#
# 1. checks the jobs (in jobs/queue/, run= present, distinct pod names, none named like the CPU worker)
#    and the shared SSH connection (open it first: ssh dsmlp true)
# 2. waits until HH:MM Pacific (today, or tomorrow if it has passed), pinging the login node every
#    15 min so the shared connection (ControlPersist 8h idle) does not expire. The laptop must stay
#    awake (no sleep/hibernate) and the WSL terminal open.
# 3. for each job in order:
#    a. STOP if it is past --last-start Pacific (the first one after HH:MM, e.g. 12:00 the same morning)
#    b. STOP if the shared SSH connection is gone
#    c. STOP if any cvl-* GPU pod exists that this run did not submit (any phase). This script never
#       deletes a pod it did not submit itself, and never cvl-worker: delete stray pods yourself.
#    d. notes how many lines runs/<RUN_ID>/env.txt has (later only lines after that are read)
#    e. submits: echo y | CVL_GPU=<model> scripts/submit_job.sh <job>; 4 min later checks the pod:
#         Running (or already Succeeded)          -> go on
#         Pending with OnDemandLeaseDenied        -> out of SU this week: delete it, move the job back
#                                                    to jobs/queue/, STOP (no retry)
#         anything else (Init/FailedMount, Failed) -> delete it, move the job back, note it in the
#                                                    ledger row, retry with the next model
#       at most 3 submissions per job (models cycle: a5000, a30, a5000); all failed -> STOP
#    f. polls the pod every 5 min until it is Succeeded or Failed (kubectl: Completed / Error), or gone.
#       SSH connection gone -> STOP (the pod keeps running; nothing is deleted).
#    g. saves the pod's status/events to the log, deletes the pod (a finished pod holds the 1-GPU
#       quota), reads the new env.txt lines and notes the outcome in the ledger row:
#         "done; failed phases: none" and pod Succeeded -> next job
#         "failed phases: <list>"                         -> STOP
#         ABORT / interrupted / no "done" line / pod Failed -> STOP (job did not finish; resubmit resumes)
#    The last job is waited for and deleted the same way.
# On STOP the remaining jobs stay in jobs/queue/ and the log says why. Exit: 0 chain completed,
# 1 stopped (job failed / gave up / time / stray pod), 3 out of SU, 4 SSH connection gone.
# Everything is logged to logs/submit_at-<date>-<time>.log (git-ignored: it contains node names).
# --dry-run: checks the jobs, the connection, the pods and each env.txt, prints the worst-case
# timeline (est_hours back to back) and runs submit_job.sh --dry-run for each job. No wait, delete or
# submit.
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

usage() {
  echo "usage: submit_at.sh HH:MM|now jobs/queue/<job>.sh [jobs/queue/<job>.sh ...] [model ...] [--last-start HH:MM] [--dry-run]"
  exit 2
}
AT="${1:-}"
[[ "$AT" = now || "$AT" =~ ^([01][0-9]|2[0-3]):[0-5][0-9]$ ]] || usage
shift
DRY=0; MODELS=(); JOBS=(); LAST_START=12:00
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --last-start) LAST_START="${2:-}"; shift ;;
    *.sh) JOBS+=("$1") ;;
    *) MODELS+=("$1") ;;
  esac
  shift
done
[[ "$LAST_START" =~ ^([01][0-9]|2[0-3]):[0-5][0-9]$ ]] || usage
[ ${#JOBS[@]} -gt 0 ] || usage
[ ${#MODELS[@]} -gt 0 ] || MODELS=(a5000 a30)
MAX_TRIES=3
CHECK_AFTER_S="${CVL_CHECK_AFTER_S:-240}"   # overrides are for tests/submit_at_sim.sh only
POLL_S="${CVL_POLL_S:-300}"
KEEPALIVE_S="${CVL_KEEPALIVE_S:-900}"
ENV_REREAD_S="${CVL_ENV_REREAD_S:-60}"
RETRY_N="${CVL_RETRY_N:-5}"                 # a failed or NotFound pod check is repeated this many times ...
RETRY_S="${CVL_RETRY_S:-60}"                # ... this far apart (5 x 60 s = ~5 min) before it is believed
TZP=America/Los_Angeles

mkdir -p "$REPO_ROOT/logs"
LOG="$REPO_ROOT/logs/submit_at-$(TZ=$TZP date +%Y%m%d-%H%M%S).log"
log() { echo "[$(TZ=$TZP date '+%Y-%m-%d %H:%M:%S %Z')] $*" | tee -a "$LOG"; }
hm() { TZ=$TZP date -d "@$1" '+%a %H:%M'; }

pod_of() { echo "cvl-$1" | tr '[:upper:]_.' '[:lower:]--' | tr -cd 'a-z0-9-' | cut -c1-50 | sed 's/-*$//'; }  # = submit_job.sh
meta_of() { grep -m1 '^# JOB-META' "$REPO_ROOT/$1" || true; }

# ---- check the jobs ---------------------------------------------------------------------------
NAMES=(); PODS=(); RUNS=(); ESTS=(); bad=0
for j in "${JOBS[@]}"; do
  case "$j" in jobs/queue/*.sh) ;; *) echo "Job must be jobs/queue/<name>.sh: $j"; bad=1; continue ;; esac
  [ -f "$REPO_ROOT/$j" ] || { echo "No such job file: $REPO_ROOT/$j"; bad=1; continue; }
  b="$(basename "$j")"; n="${b%.sh}"; m="$(meta_of "$j")"
  r="$(sed -n 's/.* run=\([A-Za-z0-9._-]*\).*/\1/p' <<<"$m")"
  e="$(sed -n 's/.*est_hours=\([0-9.]*\).*/\1/p' <<<"$m")"
  [ -n "$r" ] || { echo "No run=<RUN_ID> in the JOB-META line of $j"; bad=1; }
  p="$(pod_of "$n")"
  [ "$p" != "$WORKER_NAME" ] || { echo "Job $j would be named $p, the CPU worker: rename it"; bad=1; }
  for q in "${PODS[@]}"; do [ "$q" != "$p" ] || { echo "Two jobs map to pod $p"; bad=1; }; done
  NAMES+=("$n"); PODS+=("$p"); RUNS+=("$r"); ESTS+=("${e:-0}")
done
[ "$bad" = 0 ] || exit 1
NJ=${#JOBS[@]}

log "=== submit_at $AT, chain of $NJ: ${NAMES[*]}; models=${MODELS[*]} last_start=$LAST_START dry_run=$DRY"
log "log file: $LOG"
for i in "${!JOBS[@]}"; do log "  job $((i+1)): ${JOBS[$i]}  pod ${PODS[$i]}  run dir runs/${RUNS[$i]}  est_hours ${ESTS[$i]}"; done

# ---- cluster queries (answers on marker lines, so login-profile output is ignored) -----------------
SUBMITTED=()   # pods this run submitted: the only ones it may delete
is_ours() { local s; for s in ${SUBMITTED[@]+"${SUBMITTED[@]}"}; do [ "$s" = "$1" ] && return 0; done; return 1; }

# "name phase" per cvl-* pod except the CPU worker; returns 1 if the query failed
gpu_pods() {
  local out
  out="$({ dsmlp_ssh "kubectl get pods -o jsonpath='{range .items[*]}{\"CVL_POD \"}{.metadata.name}{\" \"}{.status.phase}{\"\\n\"}{end}' && echo CVL_OK" || true; })"
  grep -q '^CVL_OK$' <<<"$out" || return 1
  sed -n 's/^CVL_POD //p' <<<"$out" | awk -v w="$WORKER_NAME" '$1 ~ /^cvl-/ && $1 != w'
}
# phase of one pod: Pending/Running/Succeeded/Failed/Unknown, NotFound (the cluster says so), or "" if
# the query failed for any other reason (2026-12-02: a failed query was read as NotFound)
pod_phase() {
  { dsmlp_ssh "if p=\$(kubectl get pod $1 -o jsonpath='{.status.phase}' 2>/dev/null); then echo CVL_PHASE=\$p; elif kubectl get pod $1 2>&1 | grep -q '(NotFound)'; then echo CVL_PHASE=NotFound; else echo CVL_PHASE=; fi" || true; } \
    | sed -n 's/^CVL_PHASE=//p' | tail -n 1
}
# same, but a failed or NotFound answer is asked again (RETRY_N times, RETRY_S apart); any real phase wins at once
pod_phase_sure() {
  local ph k
  ph="$(pod_phase "$1")"
  for (( k=1; k<=RETRY_N; k++ )); do
    case "$ph" in ""|NotFound) ;; *) break ;; esac
    log "$1: pod check says '${ph:-no answer}', asking again in $RETRY_S s ($k/$RETRY_N)" >&2
    sleep "$RETRY_S"
    ph="$(pod_phase "$1")"
  done
  echo "$ph"
}
pod_exit() {
  { dsmlp_ssh "echo CVL_EXIT=\$(kubectl get pod $1 -o jsonpath='{.status.containerStatuses[0].state.terminated.exitCode}' 2>/dev/null)" || true; } \
    | sed -n 's/^CVL_EXIT=//p' | tail -n 1
}
pod_events() { { dsmlp_ssh "kubectl describe pod $1 | sed -n '/^Events:/,\$p' | tail -12" 2>/dev/null || true; }; }
pod_wide() { { dsmlp_ssh "kubectl get pod $1 -o wide" 2>&1 || true; }; }
delete_pod() {  # only pods this run submitted; never the CPU worker
  local p="$1"
  if [ "$p" = "$WORKER_NAME" ] || [[ "$p" != cvl-* ]] || ! is_ours "$p"; then
    log "REFUSING to delete $p: not a pod this run submitted"; return 1
  fi
  dsmlp_ssh "kubectl delete pod $p --wait=true" 2>&1 | tee -a "$LOG" || true
}
env_file() { quote_args "$REMOTE_ROOT/runs/$1/env.txt"; }
env_count() {  # lines in runs/<run>/env.txt (0 if absent); "" if the query failed
  local f; f="$(env_file "$1")"
  { dsmlp_ssh "if [ -f $f ]; then echo CVL_N=\$(wc -l < $f); else echo CVL_N=0; fi" || true; } | sed -n 's/^CVL_N=//p' | tail -n 1
}
run_bytes() {  # bytes written so far by the job (env.txt + log.txt); "" if the query failed.
  # env.txt alone only grows at phase boundaries (up to an hour apart), so log.txt counts too.
  local f; f="$(quote_args "$REMOTE_ROOT/runs/$1/env.txt" "$REMOTE_ROOT/runs/$1/log.txt")"
  { dsmlp_ssh "echo CVL_B=\$(cat $f 2>/dev/null | wc -c)" || true; } | sed -n 's/^CVL_B=//p' | tail -n 1
}
still_growing() {  # <run> <bytes before>: true only if both sizes are known and the job has written more since
  local b; [ -n "$2" ] || return 1
  b="$(run_bytes "$1")"
  [ -n "$b" ] && [ "$b" -gt "$2" ]
}
env_since() {  # lines of runs/<run>/env.txt after line $2
  local f; f="$(env_file "$1")"
  { dsmlp_ssh "[ -f $f ] && tail -n +$(( $2 + 1 )) $f | sed 's/^/CVL| /'; true" || true; } | sed -n 's/^CVL| //p'
}
ssh_alive() { ssh -O check "$SSH_HOST" >/dev/null 2>&1; }

note_ledger() {  # append a note to the newest ledger row of pod $1
  local L="$REPO_ROOT/docs/gpu-ledger.md" n t
  [ -f "$L" ] || return 0
  t="$(tr -d '#&|\\' <<<"$2")"
  n=$(grep -n "| $1 |" "$L" | tail -1 | cut -d: -f1 || true)
  [ -n "$n" ] && sed -i "${n}s# |\$# $t |#" "$L"
  return 0
}

REMAINING() { local k out=""; for (( k=$1; k<NJ; k++ )); do out+=" ${NAMES[$k]}"; done; echo "${out:- none}"; }
stop_chain() {  # stop_chain <exit code> <index of the first job not submitted> <reason>
  log "STOP: $3"
  log "not submitted (still in jobs/queue/):$(REMAINING "$2")"
  exit "$1"
}

# ---- start ------------------------------------------------------------------------------------
require_connection 2>&1 | tee -a "$LOG"
log "SSH connection OK"
if pods="$(gpu_pods)"; then
  log "cvl-* GPU pods now (worker excluded): ${pods:-none}"
  [ -z "$pods" ] || log "WARNING: these must be gone (deleted by you) by the time a job is submitted, or the chain stops"
else
  log "WARNING: could not list pods"
fi

now=$(date +%s)
if [ "$AT" = now ]; then
  target=$now
else
  target=$(TZ=$TZP date -d "today $AT" +%s)
  [ "$target" -gt "$now" ] || target=$(TZ=$TZP date -d "tomorrow $AT" +%s)
fi
day="$(TZ=$TZP date -d "@$target" +%F)"
cutoff=$(TZ=$TZP date -d "$day $LAST_START" +%s)
[ "$cutoff" -gt "$target" ] || cutoff=$(TZ=$TZP date -d "$(TZ=$TZP date -d "@$(( target + 86400 ))" +%F) $LAST_START" +%s)
[ -z "${CVL_TEST_CUTOFF_IN_S:-}" ] || cutoff=$(( $(date +%s) + CVL_TEST_CUTOFF_IN_S ))   # tests only
log "first submission $(TZ=$TZP date -d "@$target" '+%a %Y-%m-%d %H:%M %Z') (in $(( (target - now) / 60 )) min); no job starts after $(TZ=$TZP date -d "@$cutoff" '+%a %Y-%m-%d %H:%M %Z')"

if [ "$DRY" = 1 ]; then
  t=$target
  for i in "${!JOBS[@]}"; do
    n0="$(env_count "${RUNS[$i]}")"
    log "job $((i+1)) ${NAMES[$i]}: runs/${RUNS[$i]}/env.txt has ${n0:-?(query failed)} lines now"
    d=$(awk -v h="${ESTS[$i]}" 'BEGIN{printf "%d", h*3600}')
    flag=""; [ "$t" -le "$cutoff" ] || flag="  <- after $LAST_START: would NOT be submitted"
    log "  worst case (est_hours back to back, + ~10 min per hand-over): start $(hm "$t"), end $(hm $(( t + d )))$flag"
    t=$(( t + d + 600 ))
    "$REPO_ROOT/scripts/submit_job.sh" "${JOBS[$i]}" --dry-run 2>&1 | tee -a "$LOG"
  done
  log "dry run: nothing waited for, deleted or submitted"
  exit 0
fi

while :; do
  left=$(( target - $(date +%s) ))
  [ "$left" -le 0 ] && break
  sleep $(( left < KEEPALIVE_S ? left : KEEPALIVE_S ))
  if [ $(( target - $(date +%s) )) -gt 0 ]; then
    if dsmlp_ssh true >/dev/null 2>&1; then
      log "keepalive ok ($(( (target - $(date +%s)) / 60 )) min to go)"
    else
      log "keepalive FAILED: shared SSH connection lost. Run 'ssh dsmlp true' again; this script keeps waiting and checks again at $AT."
    fi
  fi
done

# ---- one job --------------------------------------------------------------------------------
# submit_one <i> <env.txt lines before>: 0 = pod Running; 1 = gave up / job itself failed; 3 = out of SU
submit_one() {
  local i="$1" base_n="$2" job="${JOBS[$1]}" base pod="${PODS[$1]}" try=0 model rc phase ev new
  base="$(basename "$job")"
  while [ "$try" -lt "$MAX_TRIES" ]; do
    model="${MODELS[$(( try % ${#MODELS[@]} ))]}"
    try=$(( try + 1 ))
    log "--- ${NAMES[$i]}: try $try/$MAX_TRIES, CVL_GPU=$model"
    [ -f "$REPO_ROOT/$job" ] || { log "$job is not in the queue (already submitted?)"; return 1; }
    set +e
    echo y | CVL_GPU="$model" "$REPO_ROOT/scripts/submit_job.sh" "$job" 2>&1 | tee -a "$LOG"
    rc=${PIPESTATUS[1]}
    set -e
    if [ "$rc" != 0 ] || [ ! -f "$REPO_ROOT/jobs/submitted/$base" ]; then
      log "submit_job.sh failed (exit $rc); trying the next model"
      continue
    fi
    SUBMITTED+=("$pod")
    log "submitted $pod; checking it in $(( CHECK_AFTER_S / 60 )) min"
    sleep "$CHECK_AFTER_S"
    pod_wide "$pod" | tee -a "$LOG"
    phase="$(pod_phase_sure "$pod")"
    ev="$(pod_events "$pod")"
    echo "$ev" >> "$LOG"
    log "phase: ${phase:-unknown}"
    case "$phase" in
      Running|Succeeded)
        log "OK: $pod is $phase on CVL_GPU=$model"
        note_ledger "$pod" "submit_at: $phase after $(( CHECK_AFTER_S / 60 )) min (CVL_GPU=$model)."
        return 0 ;;
    esac
    if [ -z "$phase" ]; then   # no answer is not "not running": never delete a pod we could not see
      log "$pod: no answer from the cluster at the $(( CHECK_AFTER_S / 60 ))-min check; not deleting it, going on to watch it"
      note_ledger "$pod" "submit_at: no answer at the $(( CHECK_AFTER_S / 60 )) min check (CVL_GPU=$model); kept watching."
      return 0
    fi
    if grep -q "OnDemandLeaseDenied" <<<"$ev"; then
      log "OnDemandLeaseDenied = out of SU this week: deleting the Pending pod, job back to the queue, no retry"
      delete_pod "$pod"
      mv "$REPO_ROOT/jobs/submitted/$base" "$REPO_ROOT/$job"
      note_ledger "$pod" "submit_at: Pending, OnDemandLeaseDenied (out of SU); deleted, job requeued."
      return 3
    fi
    if [ "$phase" = Failed ]; then
      new="$(env_since "${RUNS[$i]}" "$base_n")"
      if grep -qE 'ABORT|done; failed phases:' <<<"$new"; then
        log "$pod Failed within $(( CHECK_AFTER_S / 60 )) min and the job itself reported: $(grep -E 'ABORT|done; failed phases:' <<<"$new" | tail -1)"
        log "not retrying (another GPU would not help): deleting it, job back to the queue"
        delete_pod "$pod"
        mv "$REPO_ROOT/jobs/submitted/$base" "$REPO_ROOT/$job"
        note_ledger "$pod" "submit_at: Failed at the 4-min check, job reported an abort or failed phases; deleted, requeued."
        return 1
      fi
    fi
    log "not running after $(( CHECK_AFTER_S / 60 )) min (phase ${phase:-unknown}): deleting it and moving the job back to the queue"
    grep -E "FailedMount|FailedScheduling|Successfully assigned" <<<"$ev" | tee -a "$LOG" || true
    delete_pod "$pod"
    mv "$REPO_ROOT/jobs/submitted/$base" "$REPO_ROOT/$job"
    note_ledger "$pod" "submit_at: NOT RUNNING after $(( CHECK_AFTER_S / 60 )) min (phase ${phase:-unknown}, CVL_GPU=$model); deleted, retried."
  done
  log "GAVE UP on ${NAMES[$i]} after $MAX_TRIES submissions; the job is back in jobs/queue/"
  return 1
}

# wait_end <i>: polls until the pod has ended. Sets END_PHASE. Exits 4 if the SSH connection is gone.
wait_end() {
  local i="$1" pod="${PODS[$1]}" ph b0 fails=0 polls=0 last="" every=1
  [ "$POLL_S" -gt 0 ] && every=$(( 1800 / POLL_S )); [ "$every" -ge 1 ] || every=1
  while :; do
    sleep "$POLL_S"
    if ! ssh_alive; then
      log "SSH connection gone while ${NAMES[$i]} runs ($pod keeps running; nothing deleted)."
      stop_chain 4 $(( i + 1 )) "shared SSH connection lost"
    fi
    b0="$(run_bytes "${RUNS[$i]}")"
    ph="$(pod_phase_sure "$pod")"
    if [ -z "$ph" ]; then
      if still_growing "${RUNS[$i]}" "$b0"; then
        fails=0; log "$pod: check got no answer, but its log is still growing; keep waiting"; continue
      fi
      fails=$(( fails + 1 )); log "pod query failed ($fails in a row)"
      [ "$fails" -lt 3 ] || stop_chain 4 $(( i + 1 )) "3 pod queries in a row failed ($pod may still be running)"
      continue
    fi
    fails=0; polls=$(( polls + 1 ))
    case "$ph" in
      Succeeded|Failed) END_PHASE="$ph"; log "$pod: $ph"; return 0 ;;
      NotFound)
        # the check repeated itself for ~5 min: believe it only if the job has also stopped writing
        if still_growing "${RUNS[$i]}" "$b0"; then
          log "$pod: NotFound, but its log is still growing; keep waiting"
          last="$ph"; continue
        fi
        END_PHASE="$ph"; log "$pod: NotFound"; return 0 ;;
    esac
    # log on a change and every 30 min
    if [ "$ph" != "$last" ] || [ $(( polls % every )) = 0 ]; then log "$pod: $ph"; fi
    last="$ph"
  done
}

# outcome <phase> <exit> <env lines> -> "ok" or a reason to stop
outcome() {
  local ph="$1" ex="$2" lines="$3" done_l
  done_l="$(grep -E 'done; failed phases:' <<<"$lines" | tail -1 || true)"
  if [ -n "$done_l" ]; then
    if grep -q 'failed phases: none' <<<"$done_l"; then
      if [ "$ph" = Failed ]; then echo "pod Failed (exit ${ex:-?}) although env.txt says done, none failed"; else echo ok; fi
    else
      echo "env.txt: ${done_l#=== }"
    fi
  elif grep -q 'ABORT' <<<"$lines"; then echo "env.txt: $(grep 'ABORT' <<<"$lines" | tail -1)"
  elif grep -q 'interrupted' <<<"$lines"; then echo "env.txt: $(grep 'interrupted' <<<"$lines" | tail -1) (resubmit resumes)"
  else echo "no 'done' line in the new part of env.txt (pod $ph, exit ${ex:-?}): crashed or killed"
  fi
}

# ---- the chain --------------------------------------------------------------------------------
for i in "${!JOBS[@]}"; do
  pod="${PODS[$i]}"; run="${RUNS[$i]}"
  if [ "$i" -gt 0 ] && [ "$(date +%s)" -gt "$cutoff" ]; then
    stop_chain 1 "$i" "it is past $LAST_START Pacific; ${NAMES[$i]} would start now"
  fi
  ssh_alive || stop_chain 4 "$i" "no shared SSH connection when ${NAMES[$i]} was due (expired or laptop slept)"
  if ! pods="$(gpu_pods)"; then stop_chain 4 "$i" "could not list pods before ${NAMES[$i]}"; fi
  if [ -n "$pods" ]; then
    stop_chain 1 "$i" "cvl-* GPU pod(s) present that this run must not delete: $(tr '\n' ';' <<<"$pods") (delete them yourself, then rerun the rest of the chain)"
  fi
  base_n="$(env_count "$run")"
  [ -n "$base_n" ] || stop_chain 4 "$i" "could not read runs/$run/env.txt"
  log "=== job $((i+1))/$NJ ${NAMES[$i]}: runs/$run/env.txt has $base_n lines before submission"

  set +e; submit_one "$i" "$base_n"; rc=$?; set -e
  [ "$rc" = 0 ] || { [ "$rc" = 3 ] && stop_chain 3 "$i" "out of SU (OnDemandLeaseDenied)"; stop_chain 1 "$i" "could not get ${NAMES[$i]} running"; }

  END_PHASE=""
  wait_end "$i"
  ex=""
  if [ "$END_PHASE" != NotFound ]; then
    ex="$(pod_exit "$pod")"
    pod_wide "$pod" | tee -a "$LOG"
    pod_events "$pod" >> "$LOG"
    log "deleting finished $pod (phase $END_PHASE, exit ${ex:-?}): it holds the 1-GPU quota"
    delete_pod "$pod"
  else
    log "$pod is gone (deleted by someone else or evicted)"
  fi
  lines="$(env_since "$run" "$base_n")"
  res="$(outcome "$END_PHASE" "$ex" "$lines")"
  if [ "$res" != ok ] && ! grep -qE 'done; failed phases:|ABORT|interrupted' <<<"$lines"; then
    log "no status line yet; reading env.txt again in $ENV_REREAD_S s"
    sleep "$ENV_REREAD_S"
    lines="$(env_since "$run" "$base_n")"
    res="$(outcome "$END_PHASE" "$ex" "$lines")"
  fi
  { echo "--- new lines of runs/$run/env.txt:"; echo "$lines"; echo "---"; } >> "$LOG"
  if [ "$res" = ok ]; then
    log "${NAMES[$i]} finished cleanly (done; failed phases: none)"
    note_ledger "$pod" "submit_at: ended $(TZ=$TZP date '+%m-%d %H:%M') ($END_PHASE, exit ${ex:-?}), done, no failed phases; pod deleted."
  else
    note_ledger "$pod" "submit_at: ended $(TZ=$TZP date '+%m-%d %H:%M') ($END_PHASE, exit ${ex:-?}): $res; pod deleted; chain stopped."
    stop_chain 1 $(( i + 1 )) "${NAMES[$i]}: $res"
  fi
done
log "chain complete: ${NAMES[*]}"
exit 0
