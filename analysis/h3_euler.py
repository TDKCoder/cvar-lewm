"""H3 vs the number of flow Euler steps n (laptop). Reads the raw samples of analysis/h3_check_worker.py run
with --euler-steps 1 2 4 8 16 32 (runs/h3-euler) and H3's own outputs (runs/h3-check, runs/h3-score).

    .venv-analysis/bin/python analysis/h3_euler.py --check-n4     # sanity check only (run first; stop if it fails)
    .venv-analysis/bin/python analysis/h3_euler.py --out results/h3/euler

Sanity check: every per-item n = 4 value must match the H3 run it claims to repeat.
  * every raw predicted cost equals runs/h3-check's (tolerance 1e-5 relative: float noise), and
  * spread ratio, coverage and energy score equal runs/h3-score/*.json (coverage exactly, others 1e-4 relative).
Table: spread ratio = mean_i std_s(c_pred) / mean_i std_j(c_true) (as H3); coverage of the predicted 80% cost
interval (perfect model at S = 32: 0.753); energy score (V-statistic, spec formula). CIs: bootstrap over the 62 items.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h3_check import per_item, perfect_coverage  # noqa: E402

NS = [1, 2, 4, 8, 16, 32]
TOY = {1: 0.0, 2: 0.63 / 1.005, 4: 0.94 / 1.005, 8: 0.98 / 1.005}      # midterm 1-D toy, divided by its target
B = 10_000


def load(d: Path, run: str, n: int, tag: str, S: int = 32) -> dict:
    nt = "" if n == 4 else f"__n{n}"
    return json.loads((d / f"{run}__S{S}{nt}__{tag}.json").read_text())


def check_n4(new: Path, old: Path, score: Path, runs: list[str]) -> list[str]:
    bad = []
    for run in runs:
        a, b = load(new, run, 4, "same"), load(old, run, 4, "same")
        ca = np.array([x["c_pred"] for x in a["items"]]); cb = np.array([x["c_pred"] for x in b["items"]])
        rel = float(np.max(np.abs(ca - cb) / np.maximum(np.abs(cb), 1e-9)))
        ta = np.array([x["c_true"] for x in a["items"]]); tb = np.array([x["c_true"] for x in b["items"]])
        sj = json.loads((score / f"{run}__S32.json").read_text())
        m = per_item(a)
        sr, cov, es = m.sd_pred.mean() / m.sd_true.mean(), m.cover.mean(), m.es.mean()
        ok = dict(raw=rel <= 1e-5, truth=bool((ta == tb).all()), coverage=abs(cov - sj["coverage"]) < 1e-12,
                  spread=abs(sr - sj["spread_ratio"]) <= 1e-4 * sj["spread_ratio"], es=abs(es - sj["es"]) <= 1e-4 * sj["es"])
        print(f"{run}: max rel diff of raw costs vs H3 {rel:.1e}; spread {sr:.6f} (H3 {sj['spread_ratio']:.6f}), coverage "
              f"{cov:.6f} (H3 {sj['coverage']:.6f}), ES {es:.6f} (H3 {sj['es']:.6f}) -> {ok}")
        bad += [f"{run}:{k}" for k, v in ok.items() if not v]
    print("N4_CHECK:", "PASS" if not bad else "FAIL " + ", ".join(bad))
    return bad


def ratio_ci(m, rng, n_b=B):
    idx = rng.integers(0, len(m), (n_b, len(m)))
    sp, st = m.sd_pred.to_numpy()[idx].mean(1), m.sd_true.to_numpy()[idx].mean(1)
    return np.quantile(sp / st, [0.025, 0.975])


def mean_ci(v, rng, n_b=B):
    idx = rng.integers(0, len(v), (n_b, len(v)))
    return np.quantile(np.asarray(v)[idx].mean(1), [0.025, 0.975])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", default="runs/h3-euler")
    ap.add_argument("--old", default="runs/h3-check")
    ap.add_argument("--score", default="runs/h3-score")
    ap.add_argument("--runs", nargs="+", default=["train__flow-p0-s0", "train__flow-p0.05-s0", "train__flow-p0.15-s0",
                                                   "train-p0.15-s0-es__flow-p0.15-s0"])
    ap.add_argument("--check-n4", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    new, old, score = Path(a.new), Path(a.old), Path(a.score)
    bad = check_n4(new, old, score, a.runs)
    if a.check_n4 or bad:
        return 1 if bad else 0
    rows = []
    for run in a.runs:
        for n in NS:
            s, al = load(new, run, n, "same"), load(new, run, n, "alt")
            m, m2 = per_item(s), per_item(al)
            rng = np.random.default_rng(0)
            lo, hi = ratio_ci(m, rng); clo, chi = mean_ci(m.cover, rng); elo, ehi = mean_ci(m.es, rng)
            rows.append(dict(run=run, p=s["p"], epochs=f"{s['chosen_epoch']}/{s['epochs_run']}", n=n, spread=m.sd_pred.mean() / m.sd_true.mean(),
                             spread_lo=lo, spread_hi=hi, coverage=m.cover.mean(), cov_lo=clo, cov_hi=chi, es=m.es.mean(), es_lo=elo, es_hi=ehi,
                             sd_pred=m.sd_pred.mean(), sd_true=m.sd_true.mean(), spread_alt=m2.sd_pred.mean() / m2.sd_true.mean(), floor=m.ts.mean(),
                             cover_perfect=perfect_coverage(32)))
    r = pd.DataFrame(rows)
    out = Path(a.out or "results/h3/euler"); out.mkdir(parents=True, exist_ok=True)
    r.to_csv(out / "euler_steps.csv", index=False, float_format="%.6g")
    lines = ["| p | weights | n | spread ratio [CI] | coverage [CI] | energy score [CI] |", "|---|---|---|---|---|---|"]
    for _, x in r.iterrows():
        lines.append(f"| {x.p:g} | {x.run} ({x.epochs}) | {x.n} | {x.spread:.2f} [{x.spread_lo:.2f}, {x.spread_hi:.2f}] | "
                     f"{x.coverage:.3f} [{x.cov_lo:.3f}, {x.cov_hi:.3f}] | {x.es:.2f} [{x.es_lo:.2f}, {x.es_hi:.2f}] |")
    (out / "euler_steps.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    figure(r, out)
    return 0


def figure(r: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    col = {0.0: "#7a3d00", 0.05: "#c2600a", 0.15: "#f0a04b"}
    main_run = {0.0: "train__flow-p0-s0", 0.05: "train__flow-p0.05-s0", 0.15: "train__flow-p0.15-s0"}
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw=dict(width_ratios=[1.7, 1]))
    for ax in axs:
        ax.axhline(1, color="#444444", ls="--", lw=1.2)
        ax.set_xscale("log", base=2); ax.set_xticks(NS); ax.set_xticklabels(NS)
        ax.set_xlabel("Euler steps n"); ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
    for p in (0.05, 0.15):
        d = r[(r.p == p) & (r.run == main_run[p])]
        axs[0].errorbar(d.n * (0.97 if p == 0.05 else 1.03), d.spread, yerr=[d.spread - d.spread_lo, d.spread_hi - d.spread], color=col[p], marker="o", ms=6, lw=2, elinewidth=1, capsize=2, label=f"flow, p = {p:g}")
    axs[0].plot(list(TOY), list(TOY.values()), color="#777777", marker="s", ms=6, lw=1.5, ls=":", label="1-D toy (exact field)")
    axs[0].set_ylabel("predicted spread / true spread"); axs[0].set_ylim(-0.03, 1.15); axs[0].legend(frameon=False, loc="lower right")
    axs[0].set_title("p = 0.05 and 0.15 (1 = perfect spread)", fontsize=10)
    d = r[(r.p == 0) & (r.run == main_run[0.0])]
    axs[1].errorbar(d.n, d.spread, yerr=[d.spread - d.spread_lo, d.spread_hi - d.spread], color=col[0.0], marker="o", ms=6, lw=2, elinewidth=1, capsize=2)
    axs[1].set_ylim(bottom=0); axs[1].set_title("p = 0 (true spread is almost 0)", fontsize=10)
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(out / f"spread_vs_euler.{e}", dpi=200)


if __name__ == "__main__":
    raise SystemExit(main())
