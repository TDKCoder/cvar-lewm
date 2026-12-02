#!/usr/bin/env bash
# Local simulation test of scripts/submit_at.sh (runs on the laptop; touches no cluster).
# A fake repo in a temp dir gets a copy of submit_at.sh, a fake _common.sh whose dsmlp_ssh runs the
# command locally, a fake kubectl (pods are files), a fake ssh (only "-O check"), and a fake
# submit_job.sh. Each pod follows a scenario: <kind> <polls until it ends>.
#   ok: Succeeded + "done; failed phases: none"     failphase: Failed exit 1 + "failed phases: x:1"
#   interrupt: Failed exit 75 + "interrupted ..."    crash: Failed exit 1, nothing written
#   init: stays Pending (no lease event)             lease: Pending + OnDemandLeaseDenied
#   sshdie: Running; the SSH connection dies at the first poll
#   bash tests/submit_at_sim.sh
set -uo pipefail
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
T="${SIM_KEEP:-$(mktemp -d)}"; [ -n "${SIM_KEEP:-}" ] || trap 'rm -rf "$T"' EXIT
pass=0; fail=0
check() { if eval "$2"; then echo "  ok   $1"; pass=$((pass+1)); else echo "  FAIL $1"; fail=$((fail+1)); fi; }

mk_fakes() {
  local R="$1"
  mkdir -p "$R/scripts" "$R/jobs/queue" "$R/jobs/submitted" "$R/docs" "$R/bin" "$R/sim/pods" "$R/sim/scen" "$R/runs"
  cp "$SRC/scripts/submit_at.sh" "$R/scripts/"
  cat > "$R/scripts/_common.sh" <<'COMMON'
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SSH_HOST=sim-host-not-real; REMOTE_ROOT="$REPO_ROOT"; WORKER_NAME=cvl-worker
export PATH="$REPO_ROOT/bin:$PATH" SIM="$REPO_ROOT/sim"
dsmlp_ssh() { [ ! -e "$SIM/ssh_dead" ] || return 255; bash -c "$*"; }
require_connection() { [ ! -e "$SIM/ssh_dead" ] || { echo "no connection" >&2; exit 255; }; }
quote_args() { local out="" a; for a in "$@"; do out+="$(printf '%q' "$a") "; done; printf '%s' "${out% }"; }
COMMON
  cat > "$R/bin/ssh" <<'SSH'
#!/usr/bin/env bash
[ "${1:-}" = -O ] || { echo "fake ssh: unexpected use: $*" >&2; exit 99; }
[ ! -e "$SIM/ssh_dead" ]
SSH
  cat > "$R/bin/kubectl" <<'KUBE'
#!/usr/bin/env bash
# pod file: "<phase> <polls left> <kind> <run>"
P="$SIM/pods"; a="$*"
step() {  # one phase query: count down, then end per the scenario
  read -r ph left kind run < "$P/$1"
  if [ "$ph" = Running ] && [ "$left" -gt 0 ]; then
    [ "$kind" = sshdie ] && touch "$SIM/ssh_dead"
    left=$((left-1))
    if [ "$left" = 0 ]; then
      E="$SIM/../runs/$run/env.txt"; mkdir -p "$(dirname "$E")"
      echo "=== t start on $1 (SMOKE=0)" >> "$E"
      case "$kind" in
        ok)        ph=Succeeded; echo "=== t done; failed phases: none" >> "$E" ;;
        failphase) ph=Failed; echo "=== t done; failed phases: eval-p0-flow:1" >> "$E" ;;
        interrupt) ph=Failed; echo "=== interrupted in phase eval-p0-mix; resubmit to resume" >> "$E" ;;
        crash)     ph=Failed; : > /dev/null ;;
        vanish)    rm -f "$P/$1"; echo Running; return ;;
        abort)     ph=Failed; echo "=== t ABORT: cannot write 1500 MB under runs/x (disk quota?)" >> "$E" ;;
      esac
    fi
    echo "$ph $left $kind $run" > "$P/$1"
  fi
  echo "$ph"
}
case "$a" in
  "get pods "*) for f in "$P"/*; do [ -e "$f" ] || continue; read -r ph _ < "$f"; echo "CVL_POD $(basename "$f") $ph"; done ;;
  "get pod "*"{.status.phase}"*) n="$3"; [ -f "$P/$n" ] || { echo "Error from server (NotFound): pods $n not found" >&2; exit 1; }
    if [ -e "$SIM/flaky" ]; then c=$(cat "$SIM/flaky"); if [ "$c" -gt 0 ]; then echo $((c-1)) > "$SIM/flaky"; [ -e "$SIM/grow" ] && { run=$(cut -d" " -f4 "$P/$n"); echo tick >> "$SIM/../runs/$run/log.txt"; }; echo "Unable to connect to the server" >&2; exit 1; fi; fi
    step "$n" ;;
  "get pod "*" -o wide") echo "NAME $3 node-x" ;;
  "get pod "*exitCode*) n="$3"; read -r ph _ kind _ < "$P/$n"; case "$kind" in ok) echo 0 ;; interrupt) echo 75 ;; *) echo 1 ;; esac ;;
  "get pod "*) n="$3"; [ -e "$SIM/flaky" ] && { echo "Unable to connect to the server" >&2; exit 1; }; [ -f "$P/$n" ] && exit 0; echo "Error from server (NotFound): pods not found" >&2; exit 1 ;;
  "get pod "*exitCode*) n="$3"; read -r ph _ kind _ < "$P/$n"; case "$kind" in ok) echo 0 ;; interrupt) echo 75 ;; *) echo 1 ;; esac ;;
  "get pod "*"-o wide") echo "NAME $3 $(cut -d' ' -f1 "$P/$3" 2>/dev/null) node-x" ;;
  "describe pod "*) n="$3"; echo "Events:"; grep -q " lease " "$P/$n" 2>/dev/null && echo "  Warning OnDemandLeaseDenied out of budget"; true ;;
  "delete pod "*) n="$3"; echo "$n" >> "$SIM/deleted"; rm -f "$P/$n"; echo "pod \"$n\" deleted" ;;
  *) echo "fake kubectl: unexpected: $a" >&2; exit 99 ;;
esac
KUBE
  cat > "$R/scripts/submit_job.sh" <<'SUBMIT'
#!/usr/bin/env bash
R="$(cd "$(dirname "$0")/.." && pwd)"; J="$1"; b="$(basename "$J")"; n="${b%.sh}"; pod="cvl-$n"
[ "${2:-}" = --dry-run ] && { echo "(fake submit_job dry run $J)"; exit 0; }
read -r ans
[ -e "$R/sim/pods/$pod" ] && { echo "pod exists"; exit 1; }
run="$(sed -n 's/.* run=\([^ ]*\).*/\1/p' "$R/$J" | head -1)"
kind="$(head -1 "$R/sim/scen/$pod")"; sed -i 1d "$R/sim/scen/$pod"
k="${kind% *}"; polls="${kind#* }"
case "$k" in init|lease) ph=Pending ;; *) ph=Running ;; esac
echo "$ph $polls $k $run" > "$R/sim/pods/$pod"
mv "$R/$J" "$R/jobs/submitted/$b"
echo "| t | $n | medium | off-peak | 1 | 0.5 | $pod |  |  | x |" >> "$R/docs/gpu-ledger.md"
echo "$CVL_GPU" >> "$R/sim/models-$pod"
SUBMIT
  chmod +x "$R/bin/"* "$R/scripts/"*.sh
  echo "Running 1 0 x" > "$R/sim/pods/cvl-worker"   # the CPU worker: must never be deleted
  : > "$R/docs/gpu-ledger.md"
}
mk_job() { printf '#!/usr/bin/env bash\n# JOB-META class=medium est_hours=%s run=%s desc="sim"\n' "${3:-1}" "$2" > "$1/jobs/queue/$(basename "$2").sh"; }
scen() { shift 0; local R="$1" pod="$2"; shift 2; printf '%s\n' "$@" > "$R/sim/scen/$pod"; }
run_it() { local R="$1"; shift; CVL_CHECK_AFTER_S=0 CVL_POLL_S=0 CVL_ENV_REREAD_S=0 CVL_RETRY_S=0 bash "$R/scripts/submit_at.sh" now "$@" > "$R/out.txt" 2>&1; echo $?; }
inq() { [ -f "$1/jobs/queue/$2.sh" ]; }
gone() { [ ! -e "$1/sim/pods/cvl-$2" ]; }
worker_ok() { [ -e "$1/sim/pods/cvl-worker" ] && ! grep -qx cvl-worker "$1/sim/deleted" 2>/dev/null; }

echo "A. three jobs, all clean"
R="$T/a"; mk_fakes "$R"; for j in j1 j2 j3; do mk_job "$R" $j; scen "$R" cvl-$j "ok 2"; done
mkdir -p "$R/runs/j1"; printf '=== old start on x\n(no done line: earlier run stalled)\n' > "$R/runs/j1/env.txt"
rc=$(run_it "$R" jobs/queue/j1.sh jobs/queue/j2.sh jobs/queue/j3.sh)
check "exit 0" '[ "$rc" = 0 ]'
check "all three submitted, none left in queue" '! inq $R j1 && ! inq $R j2 && ! inq $R j3'
check "all three pods deleted after they ended" 'gone $R j1 && gone $R j2 && gone $R j3'
check "worker untouched" 'worker_ok $R'
check "ledger rows say done, no failed phases" '[ "$(grep -c "done, no failed phases; pod deleted" $R/docs/gpu-ledger.md)" = 3 ]'
check "log says chain complete" 'grep -q "chain complete: j1 j2 j3" $R/out.txt'

echo "B. second job has failed phases -> stop, third stays queued"
R="$T/b"; mk_fakes "$R"; for j in j1 j2 j3; do mk_job "$R" $j; done
scen "$R" cvl-j1 "ok 1"; scen "$R" cvl-j2 "failphase 2"; scen "$R" cvl-j3 "ok 1"
rc=$(run_it "$R" jobs/queue/j1.sh jobs/queue/j2.sh jobs/queue/j3.sh)
check "exit 1" '[ "$rc" = 1 ]'
check "j3 not submitted" 'inq $R j3'
check "reason logged" 'grep -q "STOP: j2: env.txt: t done; failed phases: eval-p0-flow:1" $R/out.txt'
check "worker untouched" 'worker_ok $R'

echo "C. first job stuck in Init on a5000 -> deleted, retried on a30; second job lease denied"
R="$T/c"; mk_fakes "$R"; mk_job "$R" j1; mk_job "$R" j2
scen "$R" cvl-j1 "init 9" "ok 1"; scen "$R" cvl-j2 "lease 9"
rc=$(run_it "$R" jobs/queue/j1.sh jobs/queue/j2.sh)
check "exit 3 (out of SU)" '[ "$rc" = 3 ]'
check "j1 tried a5000 then a30" '[ "$(tr "\n" " " < $R/sim/models-cvl-j1)" = "a5000 a30 " ]'
check "j2 tried once, pod deleted, job back in queue" '[ "$(wc -l < $R/sim/models-cvl-j2)" = 1 ] && gone $R j2 && inq $R j2'
check "worker untouched" 'worker_ok $R'

echo "D. a stray finished GPU pod from before -> chain stops, stray pod NOT deleted"
R="$T/d"; mk_fakes "$R"; mk_job "$R" j1; scen "$R" cvl-j1 "ok 1"
echo "Succeeded 0 ok x" > "$R/sim/pods/cvl-old-job"
rc=$(run_it "$R" jobs/queue/j1.sh)
check "exit 1, nothing submitted" '[ "$rc" = 1 ] && inq $R j1'
check "stray pod still there" '[ -e $R/sim/pods/cvl-old-job ] && [ ! -e $R/sim/deleted ]'
check "worker untouched" 'worker_ok $R'

echo "E. SSH connection dies while job 1 runs -> exit 4, pod not deleted"
R="$T/e"; mk_fakes "$R"; mk_job "$R" j1; mk_job "$R" j2; scen "$R" cvl-j1 "sshdie 5"; scen "$R" cvl-j2 "ok 1"
rc=$(run_it "$R" jobs/queue/j1.sh jobs/queue/j2.sh)
check "exit 4" '[ "$rc" = 4 ]'
check "j1 pod left running, j2 queued" '[ -e $R/sim/pods/cvl-j1 ] && inq $R j2'

echo "F. past --last-start when job 2 would start -> stop"
R="$T/f"; mk_fakes "$R"; mk_job "$R" j1; mk_job "$R" j2; scen "$R" cvl-j1 "ok 1"; scen "$R" cvl-j2 "ok 1"
export CVL_TEST_CUTOFF_IN_S=-1
rc=$(run_it "$R" jobs/queue/j1.sh jobs/queue/j2.sh)
unset CVL_TEST_CUTOFF_IN_S
check "exit 1, j1 ran and was deleted, j2 queued" '[ "$rc" = 1 ] && gone $R j1 && inq $R j2'
check "reason logged" 'grep -q "STOP: it is past 12:00 Pacific; j2 would start now" $R/out.txt'

echo "G. crash (nothing new in env.txt; an old 'done' line must not count) / interrupted -> stop"
R="$T/g"; mk_fakes "$R"; mk_job "$R" j1; mk_job "$R" j2; scen "$R" cvl-j1 "crash 2"; scen "$R" cvl-j2 "ok 1"
mkdir -p "$R/runs/j1"; echo "=== old done; failed phases: none" > "$R/runs/j1/env.txt"
rc=$(run_it "$R" jobs/queue/j1.sh jobs/queue/j2.sh)
check "crash: exit 1, j2 queued" '[ "$rc" = 1 ] && inq $R j2'
check "crash: reason logged" 'grep -q "STOP: j1: .*crashed or killed" $R/out.txt'
R="$T/g2"; mk_fakes "$R"; mk_job "$R" j1; mk_job "$R" j2; scen "$R" cvl-j1 "interrupt 2"; scen "$R" cvl-j2 "ok 1"
rc=$(run_it "$R" jobs/queue/j1.sh jobs/queue/j2.sh)
check "interrupted: exit 1, j2 queued" '[ "$rc" = 1 ] && inq $R j2 && grep -q "resubmit resumes" $R/out.txt'

echo "G3. job aborts (quota probe) before the 4-min check -> no retry on another GPU, stop"
R="$T/g3"; mk_fakes "$R"; mk_job "$R" j1; mk_job "$R" j2; scen "$R" cvl-j1 "abort 1" "ok 1"; scen "$R" cvl-j2 "ok 1"
rc=$(run_it "$R" jobs/queue/j1.sh jobs/queue/j2.sh)
check "exit 1, one submission only, both queued" '[ "$rc" = 1 ] && [ "$(wc -l < $R/sim/models-cvl-j1)" = 1 ] && inq $R j1 && inq $R j2 && gone $R j1'

echo "G4. polling with several Running polls logs without arithmetic errors"
R="$T/g4"; mk_fakes "$R"; mk_job "$R" j1; scen "$R" cvl-j1 "ok 8"
rc=$(run_it "$R" jobs/queue/j1.sh)
check "exit 0, no bash errors" '[ "$rc" = 0 ] && ! grep -qi "error token\|syntax error\|unbound" $R/out.txt'

echo "H. --dry-run: nothing submitted or deleted"
R="$T/h"; mk_fakes "$R"; mk_job "$R" j1 1.0; mk_job "$R" j2 9; scen "$R" cvl-j1 "ok 1"
rc=$(CVL_CHECK_AFTER_S=0 bash "$R/scripts/submit_at.sh" 01:05 jobs/queue/j1.sh jobs/queue/j2.sh --dry-run > "$R/out.txt" 2>&1; echo $?)
check "exit 0, both queued, no pods" '[ "$rc" = 0 ] && inq $R j1 && inq $R j2 && [ ! -e $R/sim/pods/cvl-j1 ] && [ ! -e $R/sim/deleted ]'
check "timeline printed" 'grep -q "worst case" $R/out.txt && grep -q "fake submit_job dry run jobs/queue/j2.sh" $R/out.txt'

echo "I. a job without run= in JOB-META is refused up front"
R="$T/i"; mk_fakes "$R"; printf '# JOB-META class=medium est_hours=1 desc="x"\n' > "$R/jobs/queue/j1.sh"
rc=$(run_it "$R" jobs/queue/j1.sh)
check "exit 1, message" '[ "$rc" = 1 ] && grep -q "No run=<RUN_ID>" $R/out.txt'

echo "J. pod check fails 3 times, then answers -> the chain goes on"
R="$T/jj"; mk_fakes "$R"; mk_job "$R" j1; mk_job "$R" j2; scen "$R" cvl-j1 "ok 6"; scen "$R" cvl-j2 "ok 1"
echo 3 > "$R/sim/flaky"
rc=$(run_it "$R" jobs/queue/j1.sh jobs/queue/j2.sh)
check "exit 0, both jobs ran" '[ "$rc" = 0 ] && ! inq $R j1 && ! inq $R j2'
check "asked again (logged)" 'grep -q "asking again" $R/out.txt'

echo "K. pod check never answers, log keeps growing for a while -> keeps waiting, then finishes"
R="$T/k"; mk_fakes "$R"; mk_job "$R" j1; scen "$R" cvl-j1 "ok 3"; mkdir -p "$R/runs/j1"
echo 20 > "$R/sim/flaky"; touch "$R/sim/grow"
rc=$(run_it "$R" jobs/queue/j1.sh)
check "exit 0" '[ "$rc" = 0 ]'
check "said it kept waiting" 'grep -q "log is still growing; keep waiting" $R/out.txt'

echo "L. pod really gone (cluster says NotFound), nothing written -> stops as before"
R="$T/l"; mk_fakes "$R"; mk_job "$R" j1; mk_job "$R" j2; scen "$R" cvl-j1 "vanish 2"; scen "$R" cvl-j2 "ok 1"
rc=$(run_it "$R" jobs/queue/j1.sh jobs/queue/j2.sh)
check "exit 1, j2 queued" '[ "$rc" = 1 ] && inq $R j2'
check "said NotFound" 'grep -q "cvl-j1: NotFound" $R/out.txt'

check "no bash runtime errors in any scenario log" '! grep -l "error token\|syntax error\|unbound variable\|command not found" $T/*/out.txt'
echo "SUBMIT_AT_SIM: $pass passed, $fail failed"
[ "$fail" = 0 ] && echo "SUBMIT_AT_SIM PASS"
