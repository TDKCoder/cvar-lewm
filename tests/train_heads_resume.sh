#!/usr/bin/env bash
# Worker-pod check for jobs/queue/train-heads-p015-s0.sh (CPU, collect smoke data). Run from the repo root:
#   scripts/remote.sh --bg smoke-train "bash scripts/snapshot_run.sh smoke-train bash tests/train_heads_resume.sh"
# 1. job smoke: SMOKE=1 bash jobs/queue/train-heads-p015-s0.sh -> exit 0, 3 runs with done.json
# 2. bit-exact resume: uninterrupted run A vs run B killed by a real SIGTERM after mix step 9
#    (CVL_SIGTERM_AT_STEP) -> exit 75, rerun -> resumes; final weights of all 3 heads identical to A
# 3. job-level resume: timeout -s TERM kills the job script mid-run -> phase exit 75, "interrupted";
#    rerun -> finishes, skipping finished heads
set -uo pipefail
source scripts/env.sh
R="$RUNS_DIR"
rm -rf "$R/smoke-job-train-heads" "$R/smoke-train-resume"
mkdir -p "$R/smoke-train-resume"

echo "##### 1. job smoke"
SMOKE=1 bash jobs/queue/train-heads-p015-s0.sh; echo "JOB_SMOKE_EXIT=$?"
ls "$R"/smoke-job-train-heads/*/done.json

echo "##### 2. bit-exact resume"
C=(scripts/withvenv.sh python -u -m cvar.predictors.train_heads --data-dir "$R/smoke-job-collect-main-grid/data"
   --p 0.15 --heads det,mix,flow --seed 0 --device cpu --smoke --max-steps 40)
"${C[@]}" --run-root "$R/smoke-train-resume/a" > "$R/smoke-train-resume/a.log" 2>&1; echo "A_EXIT=$?"
CVL_SIGTERM_AT_STEP=mix:9 "${C[@]}" --run-root "$R/smoke-train-resume/b" > "$R/smoke-train-resume/b1.log" 2>&1; echo "B1_EXIT=$? (expect 75)"
grep -E "resilience|resumed" "$R/smoke-train-resume/b1.log"
ls "$R/smoke-train-resume/b/"*/ckpt 2>/dev/null
"${C[@]}" --run-root "$R/smoke-train-resume/b" > "$R/smoke-train-resume/b2.log" 2>&1; echo "B2_EXIT=$?"
grep -E "resumed|skipping" "$R/smoke-train-resume/b2.log"
scripts/withvenv.sh python - "$R/smoke-train-resume" <<'EOF'
import sys, torch
from pathlib import Path
root = Path(sys.argv[1]); ok = True
for head in ("det", "mix", "flow"):
    a = torch.load(root / "a" / f"{head}-p0.15-s0" / "final.pt", weights_only=False)["model"]
    b = torch.load(root / "b" / f"{head}-p0.15-s0" / "final.pt", weights_only=False)["model"]
    same = a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    diff = max(float((a[k].float() - b[k].float()).abs().max()) for k in a)
    print(f"{head}: {len(a)} tensors, identical={same}, max abs diff {diff:.3g}")
    ok &= same
print("BITEXACT_RESUME", "PASS" if ok else "FAIL")
EOF

echo "##### 3. job-level resume (timeout -s TERM)"
rm -rf "$R/smoke-job-train-heads"
SMOKE=1 timeout --foreground -s TERM 40 bash jobs/queue/train-heads-p015-s0.sh; echo "T1_EXIT=$? (expect 75)"
grep -E "SIGTERM|exit 75|interrupted" "$R/smoke-job-train-heads/env.txt"
grep -hE "resilience" "$R/smoke-job-train-heads/log.txt"
SMOKE=1 bash jobs/queue/train-heads-p015-s0.sh; echo "T2_EXIT=$?"
grep -hE "resumed|skipping" "$R/smoke-job-train-heads/log.txt"
ls "$R"/smoke-job-train-heads/*/done.json
echo "##### end"
