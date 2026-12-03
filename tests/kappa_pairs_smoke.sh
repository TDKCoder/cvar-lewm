#!/usr/bin/env bash
# Worker-pod smoke test of jobs/queue/spread-kappa.sh and p015-more-pairs.sh on CPU (smoke data, 2 pairs, CEM 30 x 3):
#   scripts/remote.sh --bg smoke-kappa "bash scripts/snapshot_run.sh smoke-kappa bash tests/kappa_pairs_smoke.sh"
# 0. smoke weights: det/mix p0.15 seed 0 (reuse dir), flow seed 0, all three seed 1
# 1. spread-kappa: SIGTERM after 1 episode -> 75; rerun resumes -> 0; 4 cells x 2 pairs = 8 episodes
# 2. p015-more-pairs: 7 cells x 2 pairs x 2 seeds = 28 episodes, pairs 300-301, right weights per seed
# 3. record checks
set -uo pipefail
source scripts/env.sh
R="$RUNS_DIR"; D="$R/smoke-job-collect-main-grid/data"
find_job() { local f="jobs/queue/$1.sh"; [ -f "$f" ] || f="jobs/submitted/$1.sh"; echo "$f"; }
rm -rf "$R"/smoke-job-spread-kappa "$R"/smoke-job-p015-more-pairs "$R"/smoke-job-main-reuse "$R"/smoke-job-main-s0/train "$R"/smoke-job-main-s1/train
train() { scripts/withvenv.sh python -u -m cvar.predictors.train_heads --data-dir "$D" --p 0.15 --heads "$1" --seed "$2" --device cpu --smoke --run-root "$3" > /dev/null 2>&1; echo "TRAIN_EXIT $1 s$2 = $?"; }
echo "##### 0. weights"
train det,mix 0 "$R/smoke-job-main-reuse"; train flow 0 "$R/smoke-job-main-s0/train"; train det,mix,flow 1 "$R/smoke-job-main-s1/train"
echo "##### 1. spread-kappa, interrupted, then resumed"
E="$R/smoke-job-spread-kappa/grid/episodes.jsonl"; J="$(find_job spread-kappa)"
SMOKE=1 bash "$J" > "$R/smoke-kappa-1.out" 2>&1 & pid=$!
until [ "$( (wc -l < "$E") 2>/dev/null || echo 0)" -ge 1 ] || ! kill -0 $pid 2>/dev/null; do sleep 1; done
kill -TERM $pid; wait $pid; echo "K1_EXIT=$? (expect 75)"; echo "logged before resume: $(wc -l < "$E")"
SMOKE=1 bash "$J" > "$R/smoke-kappa-2.out" 2>&1; echo "K2_EXIT=$?"; tail -1 "$R/smoke-job-spread-kappa/env.txt"
echo "##### 2. p015-more-pairs"
SMOKE=1 bash "$(find_job p015-more-pairs)" > "$R/smoke-pairs.out" 2>&1; echo "P_EXIT=$?"; grep -E "phase .* exit|SKIP" "$R/smoke-job-p015-more-pairs/env.txt"; tail -1 "$R/smoke-job-p015-more-pairs/env.txt"
echo "##### 3. records"
scripts/withvenv.sh python - "$R" <<'PY'
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
R = Path(sys.argv[1]); ok = True
def rows(run): return [json.loads(l) for l in (R / run / "grid" / "episodes.jsonl").read_text().splitlines() if l.strip()]
k = rows("smoke-job-spread-kappa")
cells = {(r["head"], r["cell"], r["kappa"], r["S"], r["n_euler"]) for r in k}
want = {("mix", "mean@k1.15", 1.15, 8, None), ("mix", "cvar:0.25@k1.15", 1.15, 8, None), ("flow", "mean@k1.3", 1.3, 8, 4), ("flow", "cvar:0.25@k1.3", 1.3, 8, 4)}
pairs = {r["pair"] for r in k}
ckpt = {(r["head"], Path(r["ckpt"]).parts[-3]) for r in k}
g = len(k) == 8 and cells == want and pairs == {100, 101} and max(Counter((r["cell"], r["head"], r["pair"]) for r in k).values()) == 1
print("spread-kappa:", len(k), "episodes, pairs", pairs, "weights", ckpt, "OK" if g else "FAIL"); ok &= g
m = rows("smoke-job-p015-more-pairs")
c = Counter((r["head"], r["cell"], r["seed"], r["train_seed"]) for r in m)
crn = defaultdict(set)
for r in m:
    if r["plan_seeds"]: crn[(r["seed"], r["pair"])].add(r["plan_seeds"][0])
ck = {(r["head"], r["train_seed"], Path(r["ckpt"]).parts[-4] + "/" + Path(r["ckpt"]).parts[-3]) for r in m}
g = (len(m) == 28 and len(c) == 14 and set(c.values()) == {2} and {r["pair"] for r in m} == {300, 301} and all(r["seed"] == r["train_seed"] for r in m)
     and {r["seed"] for r in m} == {0, 1} and all(len(v) == 1 for v in crn.values()) and not any("kappa" in r for r in m))
print("p015-more-pairs:", len(m), "episodes; seeds", {r["seed"] for r in m}, "pairs", {r["pair"] for r in m}, "OK" if g else "FAIL")
for x in sorted(ck): print("   weights:", x)
ok &= g
print("KAPPA_PAIRS_RECORDS", "PASS" if ok else "FAIL")
PY
echo "##### end-kappa-smoke"
rm -rf "$R"/smoke-job-main-s0/train "$R"/smoke-job-main-s1/train "$R"/smoke-job-main-reuse
