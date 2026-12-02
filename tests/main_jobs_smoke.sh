#!/usr/bin/env bash
# Worker-pod test of the main-grid jobs (jobs/queue/main-s0.sh, main-s1.sh, main-s1-lite.sh, ablate-p015.sh;
# body jobs/lib/main_pipeline.sh) on CPU with smoke data and smoke CEM (30 x 3 iterations, 2 pairs). Run:
#   scripts/remote.sh --bg smoke-main "bash scripts/snapshot_run.sh smoke-main bash tests/main_jobs_smoke.sh"
# 0. fill smoke-job-main-reuse with det/mix p0.15 seed 0 (stands in for train-p0.15-s0-es)
# 1. main-s0: exit 0; trains flow p0.15 + 3 heads at p0, p0.05 (7 runs), evaluates det p0.15 / mix p0.15
#    from the reuse dir; 3 p x (det 1 + flow 3 + mix 3 cells) x 2 pairs = 42 episodes
# 2. main-s1-lite killed by SIGTERM once 3 grid episodes are logged -> exit 75; rerun -> exit 0,
#    2 p x 7 cells x 2 pairs = 28 episodes, no duplicates (EpisodeLog raises on one)
# 3. main-s1 on the same run dir: skips everything s1-lite finished, adds p0.05 -> 42 episodes
# 4. ablate-p015 (weights of smoke main-s0 + mix from the reuse dir): (4 flow + 1 mix) cells x 2 pairs = 10
#    episodes with the right n_euler / alpha / S
# 5. record checks: fields, cells, CRN (first plan seed identical across cells of a pair), det S = 1
set -uo pipefail
source scripts/env.sh
R="$RUNS_DIR"
rm -rf "$R"/smoke-job-main-s0 "$R"/smoke-job-main-s1 "$R"/smoke-job-ablate-p015 "$R"/smoke-job-main-reuse
D="$R/smoke-job-collect-main-grid/data"

echo "##### 0. reuse dir"
scripts/withvenv.sh python -u -m cvar.predictors.train_heads --data-dir "$D" --p 0.15 --heads det,mix --seed 0 \
  --device cpu --smoke --run-root "$R/smoke-job-main-reuse" > /dev/null 2>&1; echo "REUSE_EXIT=$?"
ls "$R"/smoke-job-main-reuse/*/final.pt

echo "##### 1. main-s0"
S0=jobs/queue/main-s0.sh; [ -f "$S0" ] || S0=jobs/submitted/main-s0.sh   # moved there once submitted
SMOKE=1 bash "$S0" > "$R/smoke-main-s0.out" 2>&1; echo "S0_EXIT=$? ($S0)"
grep -E "phase .* exit|SKIP|failed phases" "$R/smoke-job-main-s0/env.txt"
ls "$R"/smoke-job-main-s0/train/
wc -l < "$R/smoke-job-main-s0/grid/episodes.jsonl"

echo "##### 2. main-s1-lite: SIGTERM after 3 grid episodes, then resume"
E="$R/smoke-job-main-s1/grid/episodes.jsonl"
SMOKE=1 bash jobs/queue/main-s1-lite.sh > "$R/smoke-main-s1-lite-1.out" 2>&1 &
pid=$!
until [ "$( (wc -l < "$E") 2>/dev/null || echo 0)" -ge 3 ] || ! kill -0 $pid 2>/dev/null; do sleep 1; done
kill -TERM $pid; wait $pid; echo "L1_EXIT=$? (expect 75)"
grep -E "SIGTERM|exit 75|interrupted" "$R/smoke-job-main-s1/env.txt"
grep -hE "resilience" "$R/smoke-job-main-s1/log.txt"
echo "logged before resume: $(wc -l < "$E")"
SMOKE=1 bash jobs/queue/main-s1-lite.sh > "$R/smoke-main-s1-lite-2.out" 2>&1; echo "L2_EXIT=$?"
grep -hE "already logged" "$R/smoke-job-main-s1/log.txt" | head -3
echo "logged after resume: $(wc -l < "$E") (expect 28)"

echo "##### 3. main-s1 on the same run dir"
SMOKE=1 bash jobs/queue/main-s1.sh > "$R/smoke-main-s1.out" 2>&1; echo "S1_EXIT=$?"
grep -hE "skipping|0 episodes to run" "$R/smoke-main-s1.out" | head -12
echo "logged: $(wc -l < "$E") (expect 42)"

echo "##### 4. ablate-p015"
SMOKE=1 bash jobs/queue/ablate-p015.sh > "$R/smoke-ablate.out" 2>&1; echo "AB_EXIT=$?"
wc -l < "$R/smoke-job-ablate-p015/grid/episodes.jsonl"

echo "##### 5. record checks"
scripts/withvenv.sh python - "$R" <<'PYEND'
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
R = Path(sys.argv[1]); ok = True
def rows(run):
    return [json.loads(l) for l in (R / run / "grid" / "episodes.jsonl").read_text().splitlines() if l.strip()]
for run, want in (("smoke-job-main-s0", 42), ("smoke-job-main-s1", 42), ("smoke-job-ablate-p015", 10)):
    rs = rows(run)
    cells = Counter((r["condition"], r["head"], r["cell"], r["S"], r["n_euler"], r["alpha"]) for r in rs)
    keys = Counter((r["condition"], r["seed"], r["pair"], r["head"], r["cost"], r["alpha"], r["n_euler"], r["S"]) for r in rs)
    crn = defaultdict(set)
    for r in rs:
        if r["plan_seeds"]:
            crn[(r["condition"], r["pair"])].add(r["plan_seeds"][0])
    seeds = {r["seed"] for r in rs}; tseeds = {r["train_seed"] for r in rs}
    good = (len(rs) == want and max(keys.values()) == 1 and all(len(v) == 1 for v in crn.values())
            and all(r["S"] == 1 for r in rs if r["head"] == "det") and seeds == tseeds)
    print(f"{run}: {len(rs)} episodes (want {want}); eval seeds {seeds} train seeds {tseeds}; "
          f"duplicates {max(keys.values()) > 1}; CRN first plan seed shared across cells: {all(len(v) == 1 for v in crn.values())}")
    for c, n in sorted(cells.items(), key=str):
        print("   ", c, n)
    if run == "smoke-job-main-s0":
        reuse = {r["ckpt"].split("/")[-3] for r in rs if r["condition"] == "p0.15-medium" and r["head"] in ("det", "mix")}
        print("    p0.15 det/mix weights from:", reuse)
        good &= reuse == {"smoke-job-main-reuse"}
    if run == "smoke-job-ablate-p015":
        want_cells = {("flow", "mean@n1", 1, None, 8), ("flow", "cvar:0.25@n1", 1, 0.25, 8), ("flow", "cvar:0.5", 4, 0.5, 8),
                      ("flow", "cvar:0.25@s32", 4, 0.25, 32), ("mix", "cvar:0.25@s32", None, 0.25, 32)}
        good &= {(r["head"], r["cell"], r["n_euler"], r["alpha"], r["S"]) for r in rs} == want_cells
        mixw = {r["ckpt"].split("/")[-3] for r in rs if r["head"] == "mix"}
        print("    ablation mix weights from:", mixw)
        good &= mixw == {"smoke-job-main-reuse"}
    ok &= good
print("MAIN_JOBS_RECORDS", "PASS" if ok else "FAIL")
PYEND
echo "##### end-main-smoke"
# storage is tight (~/private quota): remove this test's model files
rm -rf "$R"/smoke-job-main-s0/train "$R"/smoke-job-main-s1/train "$R"/smoke-job-main-reuse
du -sh "$R" | tail -1
