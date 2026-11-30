#!/usr/bin/env bash
# Worker-pod check for jobs/queue/train-heads-p015-s0.sh (CPU). Run from the repo root:
#   scripts/remote.sh --bg smoke-train "bash scripts/snapshot_run.sh smoke-train bash tests/train_heads_resume.sh"
# Recipe of 2026-11-30: <= 20 epochs, val every epoch, early stop patience 3, final = best-val weights.
# Smoke: epochs of 5 steps, batch 16, <= 8 epochs; the smoke data has no val episodes, so the stopping
# decision is driven by CVL_FAKE_VAL_LOSS=0.5,0.4,0.41,0.42,0.43,0.1 -> best epoch 2, early stop after epoch 5.
# 1. job smoke: SMOKE=1 bash jobs/queue/train-heads-p015-s0.sh -> exit 0, 3 runs with done.json
# 2. early stopping + bit-exact resume: run A (uninterrupted) vs run B killed by a real SIGTERM after mix
#    step 12 (epoch 3, after the best epoch was saved) -> exit 75, rerun resumes; all 3 heads: chosen
#    epoch 2, 5 epochs run, stopped early; final weights A == B; and A == run C, which trains exactly 2
#    epochs (--max-steps 10): final.pt holds the best epoch's weights, not the last.
# 3. job-level resume: timeout -s TERM kills the job script mid-run -> phase exit 75, "interrupted";
#    rerun -> finishes, skipping finished heads
# 4. real cond-p0.15 data: validation with fixed draws (same weights -> identical val_loss for flow and mix,
#    even after training draws in between), and a flow smoke run with real val losses.
set -uo pipefail
source scripts/env.sh
R="$RUNS_DIR"
rm -rf "$R/smoke-job-train-heads" "$R/smoke-train-resume"
mkdir -p "$R/smoke-train-resume"

echo "##### 1. job smoke"
SMOKE=1 bash jobs/queue/train-heads-p015-s0.sh; echo "JOB_SMOKE_EXIT=$?"
ls "$R"/smoke-job-train-heads/*/done.json
grep -hE "CHOSEN" "$R/smoke-job-train-heads/log.txt"

echo "##### 2. early stopping + bit-exact resume"
export CVL_FAKE_VAL_LOSS=0.5,0.4,0.41,0.42,0.43,0.1
C=(scripts/withvenv.sh python -u -m cvar.predictors.train_heads --data-dir "$R/smoke-job-collect-main-grid/data"
   --p 0.15 --heads det,mix,flow --seed 0 --device cpu --smoke)
"${C[@]}" --run-root "$R/smoke-train-resume/a" > "$R/smoke-train-resume/a.log" 2>&1; echo "A_EXIT=$?"
grep -E "early stop|CHOSEN" "$R/smoke-train-resume/a.log"
"${C[@]}" --max-steps 10 --run-root "$R/smoke-train-resume/c" > "$R/smoke-train-resume/c.log" 2>&1; echo "C_EXIT=$?"
CVL_SIGTERM_AT_STEP=mix:12 "${C[@]}" --run-root "$R/smoke-train-resume/b" > "$R/smoke-train-resume/b1.log" 2>&1; echo "B1_EXIT=$? (expect 75)"
grep -E "resilience|resumed" "$R/smoke-train-resume/b1.log"
ls "$R/smoke-train-resume/b/"*/ckpt "$R/smoke-train-resume/b/"*/best.pt 2>/dev/null
"${C[@]}" --run-root "$R/smoke-train-resume/b" > "$R/smoke-train-resume/b2.log" 2>&1; echo "B2_EXIT=$?"
grep -E "resumed|skipping|early stop|CHOSEN" "$R/smoke-train-resume/b2.log"
scripts/withvenv.sh python - "$R/smoke-train-resume" <<'PYEND'
import json, sys, torch
from pathlib import Path
root = Path(sys.argv[1]); ok = True
def W(r, head):
    return torch.load(root / r / f"{head}-p0.15-s0" / "final.pt", weights_only=False)["model"]
def same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
for head in ("det", "mix", "flow"):
    a, b, c = W("a", head), W("b", head), W("c", head)
    da = json.loads((root / "a" / f"{head}-p0.15-s0" / "done.json").read_text())
    db = json.loads((root / "b" / f"{head}-p0.15-s0" / "done.json").read_text())
    stop_ok = all((d["chosen_epoch"], d["epochs_run"], d["stopped_early"], d["step"]) == (2, 5, True, 25) for d in (da, db))
    left = [f.name for f in (root / "b" / f"{head}-p0.15-s0").iterdir() if f.name in ("ckpt", "best.pt")]
    print(f"{head}: A==B {same(a, b)}  A==C(2 epochs) {same(a, c)}  chosen/run/early/step "
          f"A {da['chosen_epoch']}/{da['epochs_run']}/{da['stopped_early']}/{da['step']} "
          f"B {db['chosen_epoch']}/{db['epochs_run']}/{db['stopped_early']}/{db['step']}  leftovers {left}")
    ok &= same(a, b) and same(a, c) and stop_ok and not left
print("EARLYSTOP_BITEXACT_RESUME", "PASS" if ok else "FAIL")
PYEND
unset CVL_FAKE_VAL_LOSS

echo "##### 3. job-level resume (timeout -s TERM)"
rm -rf "$R/smoke-job-train-heads"
SMOKE=1 timeout --foreground -s TERM 12 bash jobs/queue/train-heads-p015-s0.sh; echo "T1_EXIT=$? (expect 124 = timeout fired; the job's own exit is the \"phase train exit 75\" line below)"
grep -E "SIGTERM|exit 75|interrupted" "$R/smoke-job-train-heads/env.txt"
grep -hE "resilience" "$R/smoke-job-train-heads/log.txt"
SMOKE=1 bash jobs/queue/train-heads-p015-s0.sh; echo "T2_EXIT=$?"
grep -hE "resumed|skipping" "$R/smoke-job-train-heads/log.txt"
ls "$R"/smoke-job-train-heads/*/done.json

echo "##### 4. real data: fixed-draw validation + flow smoke with real val"
D="$STABLEWM_HOME/pusht/data/main-grid-v1"
scripts/withvenv.sh python - "$D" <<'PYEND'
import sys, torch
from pathlib import Path
from cvar.predictors.heads import HeadModel
from cvar.predictors.train_heads import Windows, load_condition, validate
from cvar.utils.checkpoint import load_lewm
Z, A, starts, is_val, _ = load_condition(Path(sys.argv[1]), 0.15)
win = Windows(Z, A, "cpu"); va = torch.as_tensor(starts[is_val][:512])
lewm = load_lewm("pusht/lewm", "cpu"); ok = True
for kind in ("flow", "mix"):
    m = HeadModel(lewm, kind, torch.Generator().manual_seed(1))
    if kind == "flow":
        with torch.no_grad():
            for p in m.head.final_layer.parameters():
                p.add_(0.02 * torch.randn(p.shape, generator=torch.Generator().manual_seed(2)))
    sd0 = {k: v.clone() for k, v in m.state_dict().items()}
    v1 = validate(m, win, va, "cpu", 0)
    untouched = all(torch.equal(sd0[k], v) for k, v in m.state_dict().items())  # weights AND BN buffers
    g = torch.Generator().manual_seed(7); torch.randn(10_000, generator=g)      # training-like draws in between
    torch.rand(1000)                                                            # global RNG too
    v2 = validate(m, win, va, "cpu", 0)
    v3 = validate(m, win, va, "cpu", 1)
    print(f"{kind}: val {v1} again {v2} identical={v1 == v2}; state untouched by validate={untouched}; "
          f"other seed {v3}")
    ok &= v1 == v2 and untouched
print("FIXED_DRAW_VAL", "PASS" if ok else "FAIL")
PYEND
scripts/withvenv.sh python -u -m cvar.predictors.train_heads --data-dir "$D" --p 0.15 --heads flow --seed 0 \
  --device cpu --smoke --run-root "$R/smoke-train-resume/real" > "$R/smoke-train-resume/real.log" 2>&1; echo "REAL_EXIT=$?"
grep -E "epoch|CHOSEN|early" "$R/smoke-train-resume/real.log"
echo "##### end"
