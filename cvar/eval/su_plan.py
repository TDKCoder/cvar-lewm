"""SU plan to the Dec 10 report (weeks C-E) from measured timings (numpy + pandas; local).

    .venv-analysis/bin/python cvar/eval/su_plan.py --out results/phase0/su_plan.md

Since 2026-11-30 the planning and training costs come from the first training job on an RTX A5000
(--measured-runs, default runs/train-p0.15-s0-es/<head>-p0.15-s0/done.json; `scripts/sync.sh pull
train-p0.15-s0-es`), and assume the main grid and training also run on an A5000 (CVL_GPU=a5000):
    rollout_s(head) = planning-shaped forward, N = 300 candidates x S samples, 5 predictor steps (no
                      encoding): det S = 1, mix S = 8, flow S = 8 with 4 Euler steps
    get_cost(P) = a5 + b5 P + enc, with a5, b5 through det (P = 1) and mix (P = 8), and f (velocity MLP
                  / trunk pass) solved from flow: rollout_s(flow) = a5 + b5 x 8 (1 + 4 f)
    enc = the A30 fit's intercept a (encoding of goal + start and fixed per-call cost, not in rollout_s):
          an upper bound
    training run = measured seconds per epoch (wall time incl. validation / epochs run) x epochs:
          expected det / mix as many epochs as at p0.15 (patience stop), flow 40 (the cap);
          pessimistic every head 40.
Without --measured-runs it falls back to the A30 model below.

Inputs (measured in smoke-eval-pusht, A30):
  results/phase0/gpu_timing.json                        get_cost medians at N = 300..4800; encode and
                                                        4-process env rates
  runs/phase0-gpu-eval-pusht/kickcheck/episodes.jsonl   plan calls per episode per condition,
                                                        non-planning time, kick-check episode times

Planning cost (decision 2026-11-14 "Predictor heads share one trunk"):
    get_cost(P) = a + b P   (least squares on the four medians; N = 300 P candidate rollouts)
    P = trunk passes per candidate: deterministic 1 (S = 1); mixture S (one trunk pass per sample;
        the K linear readouts are free); flow S (1 + f n_euler): the trunk runs once per sample and
        step, each Euler step reruns only the velocity MLP, assumed to cost f = 0.1 of a trunk pass
    plan call = 30 CEM iterations x get_cost(P)
    episode   = c_p x plan call + e    (c_p = mean plan calls per episode at that p, kick check)
Training cost (NOT measured; re-time in the first training job):
    one forward of the trunk on one window ~ b / (300 x 5)  (a get_cost candidate = 5 predictor calls)
    one training window ~ 3 x forward (forward + backward), x (1 + f) for the flow head
    run = windows per condition x epochs x that   (windows ~ env steps; 100 epochs = upstream max_epochs)
SU = (GPU-h + jobs x per-job overhead) x 1.25 buffer x 0.5 (medium, off-peak). Pessimistic column:
c = 2 plan calls in every episode and training 2x the estimate.
Plan (decision 2026-11-29 "Replan to Dec 10"): seed 0 is the core (training seed 0 = eval seed 0, pairs
100-199); the pretrained reference row keeps its 2 eval seeds (the queued job, as smoke-tested).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ITER, BUF, OFFPEAK = 30, 1.25, 0.5
PAIRS, SEEDS = 100, 1               # core: seed 0 only (decision 2026-11-29)
REF_SEEDS = 2                       # reference row: eval seeds 0 and 1 (jobs/queue/ref-pretrained-pusht.sh)
JOB_OVERHEAD_H = (185 + 90) / 3600  # venv cold build (measured) + pod start (~1.5 min, not measured)
STEPS_PER_COND = 494_462            # python -m cvar.data.collect --plan-only (collect-main-grid header)
EPOCHS = 100                        # A30 fallback only (config/train/lewm.yaml trainer.max_epochs)
CAP = 40                            # epoch cap (decision 2026-11-30 "Epoch cap 40 for all heads")
WEEK_CAP = 10.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timing", default="results/phase0/gpu_timing.json")
    ap.add_argument("--episodes", default="runs/phase0-gpu-eval-pusht/kickcheck/episodes.jsonl")
    ap.add_argument("--n-euler", type=int, default=4)
    ap.add_argument("--mlp-frac", type=float, default=0.1, help="velocity-MLP pass / trunk pass")
    ap.add_argument("--S", type=int, default=8, help="main-grid samples per candidate")
    ap.add_argument("--measured-runs", default="runs/train-p0.15-s0-es", help="'' = A30 fallback")
    ap.add_argument("--spent-low", type=float, default=None, help="SU spent this week, low estimate")
    ap.add_argument("--spent-high", type=float, default=None, help="SU spent this week, high estimate")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    f, ne = a.mlp_frac, a.n_euler
    meas = None
    if a.measured_runs and Path(a.measured_runs).is_dir():
        meas = {h: json.load(open(Path(a.measured_runs) / f"{h}-p0.15-s0" / "done.json")) for h in ("det", "mix", "flow")}

    t = json.load(open(a.timing))
    N = np.array([r["N"] for r in t["get_cost"]], float)
    m = np.array([r["median_s"] for r in t["get_cost"]])
    b, a0 = np.polyfit(N / 300, m, 1)
    df = pd.read_json(a.episodes, lines=True)
    c = {p: float(df[df.condition == cond].plan_calls.mean())
         for p, cond in ((0.0, "p0"), (0.05, "p0.05-medium"), (0.15, "p0.15-medium"))}
    e = float((df.episode_time_s - df.plan_times_s.apply(sum)).median())
    P_meas = N.max() / 300
    env_rate = t["parallel_env"]["aggregate_steps_per_s"]
    enc_rate = t["encode"]["frames_per_s"]
    t_fwd = b / (300 * 5)
    a30 = (a0, b)
    if meas:
        r = {h: meas[h]["rollout_s_median"]["seconds"] for h in meas}
        S_m = meas["mix"]["rollout_s_median"]["S"]
        assert meas["det"]["rollout_s_median"]["S"] == 1 and meas["flow"]["rollout_s_median"]["S"] == S_m
        b5 = (r["mix"] - r["det"]) / (S_m - 1)
        a5 = r["det"] - b5
        f = ((r["flow"] - a5) / (b5 * S_m) - 1) / meas["flow"]["rollout_s_median"]["n_euler"]
        a0, b = a5 + a30[0], b5            # + encoding / fixed per-call cost (A30 intercept, upper bound)
        ep_s = {h: meas[h]["wall_s_this_pod"] / meas[h]["epochs_run"] for h in meas}

    def plan_s(P):
        return ITER * (a0 + b * P)

    def ep_h(P, p, pess=False):
        return ((2 if pess else c[p]) * plan_s(P) + e) / 3600

    def P_of(head, S=a.S, n_euler=ne):
        return {"det": 1, "mix": S, "flow": S * (1 + f * n_euler)}[head]

    def eval_h(head, ps, n_ep_per_p, pess=False, **kw):
        return sum(n_ep_per_p * ep_h(P_of(head, **kw), p, pess) for p in ps)

    def train_h(head, runs, pess=False):
        if meas:
            ep = CAP if (pess or head == "flow") else meas[head]["epochs_run"]
            return runs * ep_s[head] * ep / 3600
        per = STEPS_PER_COND * EPOCHS * 3 * t_fwd * (1 + f if head == "flow" else 1) / 3600
        return runs * per * (2 if pess else 1)

    def collect_h(conds, pess=False):
        steps = conds * STEPS_PER_COND
        return steps / (1 / (1 / env_rate + 1 / enc_rate) if pess else env_rate) / 3600

    P3 = (0.0, 0.05, 0.15)
    if meas:
        gpu = "A5000 timings from the first training job (train-p0.15-s0-es); plan calls per episode from the A30 kick check"
    else:
        gpu = "A30 timings from smoke-eval-pusht"
    L = [f"# SU plan to the Dec 10 report, weeks C-E ({gpu})", ""]
    if meas:
        L += [f"A5000 planning-shaped rollouts (N = 300 x S, 5 steps, no encoding): det {r['det']:.4f} s (S = 1), "
              f"mix {r['mix']:.4f} s (S = {S_m}), flow {r['flow']:.4f} s (S = {S_m}, 4 Euler steps) -> "
              f"a5 = {a5:.4f}, b5 = {b5:.4f} s per trunk pass, velocity MLP f = {f:.3f} of a trunk pass. "
              f"Plus {a30[0]:.4f} s per get_cost for encoding goal + start (the A30 fit's intercept, an upper bound). "
              f"For comparison the A30 fit: get_cost(P) = {a30[0]:.4f} + {a30[1]:.4f} P "
              f"(P = 8: {a30[0] + 8 * a30[1]:.3f} s; A5000 model: {a0 + 8 * b:.3f} s). "
              "The eval jobs must then run on an A5000 (CVL_GPU=a5000).",
              f"Training, measured per epoch (wall time incl. validation / epochs run, 3,255 steps): det "
              f"{ep_s['det']:.0f} s, mix {ep_s['mix']:.0f} s, flow {ep_s['flow']:.0f} s. Expected epochs: det "
              f"{meas['det']['epochs_run']}, mix {meas['mix']['epochs_run']} (as at p0.15), flow {CAP} (the cap); "
              f"pessimistic {CAP} for every head.", ""]
    L += [f"get_cost(P) = {a0:.4f} + {b:.4f} P s" + (" (A5000 model above)" if meas else f" (fit to P = 1..{P_meas:.0f}; max residual "
          f"{np.abs(a0 + b * N / 300 - m).max():.4f} s)") + f". Plan call = {ITER} x get_cost(P). Plan calls per episode "
          f"(kick check, pretrained LeWM): c = {c[0.0]:.2f} / {c[0.05]:.2f} / {c[0.15]:.2f} at p = 0 / 0.05 / 0.15 "
          f"(medium); non-planning time e = {e:.3f} s per episode.",
          f"P = trunk passes per candidate: deterministic 1; mixture S; flow S x (1 + {f:.3f} x {ne} Euler steps) = "
          f"{1 + f * ne:.2f} S (the velocity MLP costs f = {f:.3f} of a trunk pass: "
          + ("measured on the A5000)." if meas else "assumed; re-time once the head exists)."),
          f"One (head, cost) run of the main grid = 3 p x {SEEDS} seed (seed 0) x {PAIRS} pairs = {3 * SEEDS * PAIRS} episodes. "
          "GPU-h below are before the 1.25x buffer.", ""]

    # --- per-method table
    L += ["## Main grid per method, GPU-h per (head, cost) run", "",
          "| head | cost | S = 4: P | GPU-h | S = 8: P | GPU-h | S = 16: P | GPU-h | S = 8, c = 2 |", "|---|---|---|---|---|---|---|---|---|"]
    for head, name in (("det", "deterministic"), ("mix", "mixture"), ("flow", "flow")):
        for cost in ("mean", "mean+std", "CVaR_0.25"):
            if head == "det" and cost != "mean":
                L.append(f"| {name} | {cost} | same plans as mean (S = 1): run once, reported in all three columns |"
                         " | | | | | |")
                continue
            cells = []
            for S in (4, 8, 16):
                P = P_of(head, S)
                cells += [f"{P:.3g}", f"{eval_h(head, P3, SEEDS * PAIRS, S=S):.2f}"]
            L.append(f"| {name} | {cost} | " + " | ".join(cells) + f" | {eval_h(head, P3, SEEDS * PAIRS, True):.2f} |")

    def grid_h(S, pess=False):
        return eval_h("det", P3, SEEDS * PAIRS, pess, S=S) + 3 * (eval_h("mix", P3, SEEDS * PAIRS, pess, S=S)
                                                                  + eval_h("flow", P3, SEEDS * PAIRS, pess, S=S))

    L += ["", "| S | grid GPU-h (7 runs, seed 0) | SU off-peak (x1.25, 2 jobs) | pessimistic (c = 2) SU |", "|---|---|---|---|"]
    for S in (4, 8, 16):
        su = lambda h: (h + 2 * JOB_OVERHEAD_H) * BUF * OFFPEAK
        L.append(f"| {S}{' (main grid)' if S == a.S else ''} | {grid_h(S):.1f} | {su(grid_h(S)):.1f} | {su(grid_h(S, True)):.1f} |")
    L += ["", f"Edge case: at S = 4, CVaR_0.25 is the max of 4 samples (ceil(0.25 x 4) = 1); at S = 8 it is the "
          f"mean of the 2 largest. Hence S = {a.S}. (The S sweep is cut; the rows for S = 4 and 16 are for reference.)", ""]

    # --- items
    kc = df.episode_time_s.sum() / 3600
    def opt_h(pess=False):  # optional: flow, n_euler = 1, p = 0.15, 3 costs x 100 pairs (n = 4 is the main grid's)
        return 3 * eval_h("flow", (0.15,), SEEDS * PAIRS, pess, n_euler=1)

    def train_set(heads, conds, pess=False):
        return sum(train_h(h, conds * SEEDS, pess) for h in heads)

    def ref_h(pess=False):
        return eval_h("det", P3, REF_SEEDS * PAIRS, pess)

    items = [  # week, item, GPU-h fn(pessimistic), jobs. Week C's SU expire Mon Nov 30 00:00 Pacific.
        ("C", "eviction test (pairs 50-99 kick check, killed + resumed)", lambda p: kc * (1 + p), 2),
        ("C", "collect + encode, 3 main-grid conditions", lambda p: collect_h(3, p), 1),
        ("D", f"pretrained-LeWM reference row ({REF_SEEDS * 3 * PAIRS} ep: 3 p x eval seeds 0, 1; requeued, the Nov 29 "
              "submission left no run dir)", ref_h, 1),
    ]
    if meas:
        done_h = sum(meas[h]["wall_s_this_pod"] for h in meas) / 3600
        items += [
            ("D", "DONE: train seed 0, 3 heads at p = 0.15, 20-epoch cap (measured wall time, training only)",
             lambda p: done_h, 1),
            ("D", f"train flow p = 0.15 (rerun, cap {CAP}) + 3 heads at p = 0, 0.05 (7 runs, one job)",
             lambda p: train_h("flow", 1, p) + train_set(("det", "mix", "flow"), 2, p), 1),
        ]
    else:
        items += [
            ("D", "train seed 0, 3 heads at p = 0.15 (3 runs; logs per-step time = the training-time measurement)",
             lambda p: train_set(("det", "mix", "flow"), 1, p), 1),
            ("D", "train seed 0, 3 heads at p = 0, 0.05 (6 runs; re-sized from the first job's timing)",
             lambda p: train_set(("det", "mix", "flow"), 2, p), 2),
        ]
    items += [
        ("D", f"main grid, seed 0 (7 runs x 300 ep, S = {a.S})", lambda p: grid_h(a.S, p), 2),
        ("D", "calibration study H3 (CPU worker: true rollouts + head samples)", lambda p: 0.0, 0),
        ("E", "OPTIONAL if time: flow n_euler = 1 at p = 0.15, 3 costs x 100 ep (n = 4 from the main grid)", opt_h, 1),
    ]
    rows = []
    for wk, name, fn, jobs in items:
        h, hp = fn(False), fn(True)
        su, sup = ((x + jobs * JOB_OVERHEAD_H) * BUF * OFFPEAK for x in (h, hp))
        rows.append((wk, name, h, hp, su, sup, jobs))
    L += ["## Week-by-week (10 SU per week, Mon 00:00-Mon 00:00 Pacific, no carry-over; 12 h max per job)", "",
          "| week | item | GPU-h | GPU-h pessimistic | jobs | SU off-peak | SU pessimistic |", "|---|---|---|---|---|---|---|"]
    for wk, name, h, hp, su, sup, jobs in rows:
        L.append(f"| {wk} | {name} | {h:.2f} | {hp:.2f} | {jobs} | {su:.2f} | {sup:.2f} |")
    L += ["", "| week | dates | SU off-peak | pessimistic | of 10 |", "|---|---|---|---|---|"]
    dates = {"C": "Nov 23-29 (expires Mon Nov 30 00:00)", "D": "Nov 30-Dec 6", "E": "Dec 7-9 (report Thu Dec 10)"}
    for wk in "CDE":
        s = sum(r[4] for r in rows if r[0] == wk)
        sp = sum(r[5] for r in rows if r[0] == wk)
        L.append(f"| {wk} | {dates[wk]} | {s:.1f} | {sp:.1f} | {'over' if sp > WEEK_CAP else 'ok'} |")
    core = [r for r in rows if not r[1].startswith("OPTIONAL")]
    tot, totp = sum(r[4] for r in core), sum(r[5] for r in core)
    L += ["", f"Core plan (weeks C-D, without the optional item): {tot:.1f} SU expected, {totp:.1f} pessimistic.",
          "Cut (decision 2026-11-29): TwoRoom, randomize_physics (drag and mass), beta sweep, S sweep,",
          "the compute-matched control, seed 1, the separate training-timing job. Not planned (neither kept nor",
          "cut; open): alpha in {0.1, 0.5}, Euler n in {2, 8}.",
          (f"Per-run training estimate (A5000, measured per epoch): det {train_h('det', 1):.2f}, mix "
           f"{train_h('mix', 1):.2f}, flow {train_h('flow', 1):.2f} GPU-h; {CAP} epochs: det {train_h('det', 1, True):.2f}, "
           f"mix {train_h('mix', 1, True):.2f}. SU already spent (incl. the stopped and stuck submissions) is in "
           "docs/gpu-ledger.md; this table is the plan, not the spend."
           if meas else
           f"Per-run training estimate: {train_h('det', 1):.2f} GPU-h (det/mixture), {train_h('flow', 1):.2f} (flow) "
           f"on one condition ({STEPS_PER_COND:,} windows x {EPOCHS} epochs at {3 * t_fwd * 1e6:.0f} us per window): "
           "an extrapolation from inference timings, not a measurement."),
          f"Longest single job: main grid flow runs of one seed = "
          f"{3 * eval_h('flow', P3, PAIRS, True):.1f} GPU-h pessimistic (limit 12 h).",
          ("Caveats: the A5000 model is fit through P = 1 and 8 (flow at S = 8 is P = 8.7, measured directly); "
           "get_cost on an A30 takes ~1.8x longer at S = 8 (1.15x for det; A30 fit); c comes from the pretrained head (a weaker head "
           if meas else f"Caveats: P > {P_meas:.0f} extrapolates the get_cost fit; c comes from the pretrained head (a weaker head ")
          + "succeeds less often, so c -> 2: the pessimistic column)."]

    # --- Dec 3 plan (decision 2026-11-30 "Replan to Thu Dec 3"): the four queued jobs
    if meas:
        P2 = (0.15, 0.0)
        PH_TRAIN, PH_EVAL, PER_RUN = 2 / 60, 0.5 / 60, 1 / 60  # data+model load, model load, rollout timing (assumed)

        def job(train_fn, eval_fn, n_train_ph, n_eval_ph, n_runs):
            def fn(pess):
                return (train_fn(pess) + eval_fn(pess) + JOB_OVERHEAD_H + n_train_ph * PH_TRAIN
                        + n_eval_ph * PH_EVAL + n_runs * PER_RUN)
            return fn

        def grid_ps(ps, pess):
            return eval_h("det", ps, PAIRS, pess) + 3 * (eval_h("mix", ps, PAIRS, pess) + eval_h("flow", ps, PAIRS, pess))

        jobs = {
            "main-s0": job(lambda q: train_h("flow", 1, q) + train_set(("det", "mix", "flow"), 2, q),
                           lambda q: grid_ps(P3, q), 3, 9, 7),
            "main-s1": job(lambda q: train_set(("det", "mix", "flow"), 3, q), lambda q: grid_ps(P3, q), 3, 9, 9),
            "main-s1-lite": job(lambda q: train_set(("det", "mix", "flow"), 2, q), lambda q: grid_ps(P2, q), 2, 6, 6),
            "ablate-p015": job(lambda q: 0.0, lambda q: 2 * eval_h("flow", (0.15,), PAIRS, q, n_euler=1)
                               + 2 * eval_h("flow", (0.15,), PAIRS, q), 0, 1, 0),
        }
        L += ["", "## Dec 3 plan: the queued jobs (A5000, off-peak, x1.25 buffer)", "",
              "Expected = det/mix epochs as at p0.15, flow to the 40-epoch cap, plan calls per episode as the "
              "pretrained head; pessimistic = every head 40 epochs, 2 plan calls per episode. Includes pod start + "
              f"venv ({JOB_OVERHEAD_H * 60:.0f} min), data/model loads ({PH_TRAIN * 60:.0f} min per training phase, "
              f"{PH_EVAL * 60:.1f} per eval phase) and rollout timing ({PER_RUN * 60:.0f} min per trained run).", "",
              "| job | GPU-h expected | GPU-h pessimistic | SU off-peak expected | SU off-peak pessimistic | SU if all at peak (pess.) |",
              "|---|---|---|---|---|---|"]
        js = {}
        for name, fn in jobs.items():
            h, hp = fn(False), fn(True)
            js[name] = (h * BUF * OFFPEAK, hp * BUF * OFFPEAK)
            L.append(f"| {name} | {h:.2f} | {hp:.2f} | {js[name][0]:.2f} | {js[name][1]:.2f} | {hp * BUF:.2f} |")
        combos = [("main-s0 + main-s1 + ablate-p015", ("main-s0", "main-s1", "ablate-p015")),
                  ("main-s0 + main-s1-lite + ablate-p015", ("main-s0", "main-s1-lite", "ablate-p015"))]
        L += ["", "| combination | SU off-peak: expected - pessimistic |", "|---|---|"]
        for label, names in combos:
            lo, hi = sum(js[n][0] for n in names), sum(js[n][1] for n in names)
            L.append(f"| {label} | {lo:.1f} - {hi:.1f} |")
        if a.spent_low is not None:
            L += ["", f"Already spent this week (Mon Nov 30 on; estimated from docs/gpu-ledger.md, the dashboard is down): "
                  f"{a.spent_low:.1f} - {a.spent_high:.1f} SU, so {WEEK_CAP - a.spent_high:.1f} - {WEEK_CAP - a.spent_low:.1f} "
                  "SU are left of 10."]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
