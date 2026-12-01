#!/usr/bin/env bash
# Worker-pod check for jobs/queue/train-heads-s0-cap40.sh and the trainer's 40-epoch cap / --extend
# (decision 2026-11-30 "Epoch cap 40 for all heads"). Run from the repo root:
#   scripts/remote.sh --bg smoke-cap40 "bash scripts/snapshot_run.sh smoke-cap40 bash tests/train_heads_cap40.sh"
# 1. job smoke: SMOKE=1 job -> exit 0, 7 runs with done.json (flow p0.15; det/mix/flow at p0, p0.05);
#    runs stopped by patience have no ckpt/ or best.pt, runs that hit the cap keep both
# 2. --extend, bit-exact: fake val strictly decreasing (never stops). X: --epochs 3 -> ends at the cap,
#    keeps ckpt/ + best.pt; rerun without --extend skips; X --epochs 6 --extend continues to 6;
#    Y: --epochs 6 straight. final weights X == Y, chosen epoch 6, done_e3.json + final_e3.pt kept.
# 3. job-level SIGTERM (timeout 15 s) -> exit 75 ("interrupted"); rerun finishes all 7 runs.
set -uo pipefail
source scripts/env.sh
R="$RUNS_DIR"; T="$R/smoke-train-cap40"
rm -rf "$R/smoke-job-train-cap40" "$T"; mkdir -p "$T"

echo "##### 1. job smoke"
SMOKE=1 bash jobs/queue/train-heads-s0-cap40.sh; echo "JOB_SMOKE_EXIT=$?"
ls "$R"/smoke-job-train-cap40/*/done.json | wc -l
for d in "$R"/smoke-job-train-cap40/*-s0; do
  echo "$(basename "$d"): $(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print("chosen", d["chosen_epoch"], "run", d["epochs_run"], "early", d["stopped_early"], "kept", d["kept_ckpt_for_extend"])' "$d/done.json") files: $(ls "$d" | tr '\n' ' ')"
done

echo "##### 2. --extend, bit-exact"
export CVL_FAKE_VAL_LOSS=0.9,0.8,0.7,0.6,0.5,0.4,0.3,0.2
C=(scripts/withvenv.sh python -u -m cvar.predictors.train_heads --data-dir "$R/smoke-job-collect-main-grid/data"
   --p 0.05 --heads det,flow --seed 0 --device cpu --smoke)
"${C[@]}" --epochs 3 --run-root "$T/x" > "$T/x1.log" 2>&1; echo "X1_EXIT=$?"
ls "$T"/x/*-s0/
"${C[@]}" --epochs 6 --run-root "$T/x" > "$T/x2.log" 2>&1; echo "X2_EXIT=$? (no --extend: expect skipping)"
grep -E "skipping" "$T/x2.log"
"${C[@]}" --epochs 6 --extend --run-root "$T/x" > "$T/x3.log" 2>&1; echo "X3_EXIT=$?"
grep -E "extend|resumed|CHOSEN" "$T/x3.log"
"${C[@]}" --epochs 6 --run-root "$T/y" > "$T/y.log" 2>&1; echo "Y_EXIT=$?"
scripts/withvenv.sh python - "$T" <<'PYEND'
import json, sys, torch
from pathlib import Path
root = Path(sys.argv[1]); ok = True
for head in ("det", "flow"):
    x, y = root / "x" / f"{head}-p0.05-s0", root / "y" / f"{head}-p0.05-s0"
    wx = torch.load(x / "final.pt", weights_only=False)["model"]; wy = torch.load(y / "final.pt", weights_only=False)["model"]
    same = wx.keys() == wy.keys() and all(torch.equal(wx[k], wy[k]) for k in wx)
    dx, dy, d3 = (json.loads((p).read_text()) for p in (x / "done.json", y / "done.json", x / "done_e3.json"))
    good = (same and dx["chosen_epoch"] == dy["chosen_epoch"] == 6 and d3["chosen_epoch"] == 3
            and dx["step"] == dy["step"] == 30 and (x / "final_e3.pt").exists() and (x / "ckpt").is_dir())
    print(f"{head}: X==Y {same}  chosen X {dx['chosen_epoch']} Y {dy['chosen_epoch']} (e3 {d3['chosen_epoch']})  "
          f"steps {dx['step']}/{dy['step']}  files {sorted(f.name for f in x.iterdir())}")
    ok &= good
print("EXTEND_BITEXACT", "PASS" if ok else "FAIL")
PYEND
unset CVL_FAKE_VAL_LOSS

echo "##### 3. job-level SIGTERM"
rm -rf "$R/smoke-job-train-cap40"
SMOKE=1 timeout --foreground -s TERM 15 bash jobs/queue/train-heads-s0-cap40.sh; echo "T1_EXIT=$? (124 = timeout fired; the job's own exit is the 'phase ... exit 75' line)"
grep -E "SIGTERM|exit 75|interrupted" "$R/smoke-job-train-cap40/env.txt"
SMOKE=1 bash jobs/queue/train-heads-s0-cap40.sh; echo "T2_EXIT=$?"
grep -hE "resumed|skipping" "$R/smoke-job-train-cap40/log.txt"
ls "$R"/smoke-job-train-cap40/*/done.json | wc -l
echo "##### end"
