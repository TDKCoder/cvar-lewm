"""Final p0.15 numbers (plan of 2026-12-02, fac1fc3: pool all pairs and both seeds, report whatever they show). Laptop.

    .venv-analysis/bin/python analysis/final_p015.py --out results/final-p015

Pairs 100-199 (main-s0, main-s1) and 300-399 (p015-more-pairs), training seeds 0 and 1 (eval seed = training seed), p0.15, S = 8.
Each cell: 200 pairs x 2 episodes. 95% CI: bootstrap over the 200 pairs, both seeds' episodes of a pair together. Paired numbers:
main_grid.paired_diff, rechecked by seed_tables.indep (pure Python). Also shown: pairs 300-399 alone, for comparison with 100-199.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import main_grid as mg  # noqa: E402
from seed_tables import indep  # noqa: E402

DET = ("det", "mean")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    out = Path(a.out); (out / "figs").mkdir(parents=True, exist_ok=True)
    old = pd.concat([mg.load(["runs/main-s0/grid"], [0]), mg.load(["runs/main-s1/grid"], [1])], ignore_index=True)
    new = mg.load(["runs/p015-more-pairs/grid"], [0, 1])
    old, new = old[old.p == 0.15], new[new.p == 0.15]
    allp = pd.concat([old, new], ignore_index=True)
    assert set(new.pair_uid).isdisjoint(set(old.pair_uid))
    scopes = {"all pairs (100-199 + 300-399), seeds 0+1": allp, "pairs 300-399 only, seeds 0+1": new, "pairs 100-199 only, seeds 0+1 (as reported before)": old}
    L, rows, bad = [], [], []
    for name, df in scopes.items():
        c = mg.cell_stats(df)
        c.to_csv(out / f"cells_{name.split(',')[0].split(' (')[0].replace(' ', '_')}.csv", index=False, float_format="%.6g")
        order = {"det": 0, "mix": 1, "flow": 2}
        c = c.sort_values(["head", "score"], key=lambda s: s.map(order) if s.name == "head" else s)
        L += [f"# {name}: cells", "", "| head | score | pairs | episodes | success % [CI] | worst-10% cost [CI] | full-kick rate [CI] |", "|---|---|---|---|---|---|---|"]
        for r in c.itertuples():
            L.append(f"| {r.head} | {r.score} | {r.n_pairs} | {r.n_episodes} | {100*r.success:.1f} [{100*r.success_lo:.1f}, {100*r.success_hi:.1f}] | "
                     f"{r.worst10:.1f} [{r.worst10_lo:.1f}, {r.worst10_hi:.1f}] | {r.full_rate:.3f} [{r.full_rate_lo:.3f}, {r.full_rate_hi:.3f}] |")
        L.append("")
        best = {h: c[c["head"] == h].sort_values("success", ascending=False).iloc[0].score for h in ("mix", "flow")}
        comps = [("PRE-REGISTERED (seeds 0+1 number)", ("mix", "mean+std"), DET), ("H1", ("mix", "mean"), DET), ("H1", ("flow", "mean"), DET),
                 ("H1, best score after the fact", ("mix", best["mix"]), DET), ("H1, best score after the fact", ("flow", best["flow"]), DET),
                 ("H2", ("mix", "cvar0.25"), ("mix", "mean")), ("H2", ("flow", "cvar0.25"), ("flow", "mean"))]
        for kind, x, y in comps:
            d = mg.paired_diff(df, x, y, 0.15)
            pt, s, w = indep(df, x, y, 0.15)
            tag = f"{name}:{x}-{y}"
            if abs(pt[0] - d["d_success"]) > 1e-9 or abs(pt[1] - d["d_worst10"]) > 1e-6:
                bad.append(tag + " point")
            if max(abs(s[0] - d["d_success_lo"]), abs(s[1] - d["d_success_hi"])) > 0.015:
                bad.append(tag + " success CI")
            wd = d["d_worst10_hi"] - d["d_worst10_lo"]
            if max(abs(w[0] - d["d_worst10_lo"]), abs(w[1] - d["d_worst10_hi"])) > 0.1 * wd:
                bad.append(tag + " worst10 CI")
            rows.append(dict(scope=name, kind=kind, **d))
    D = pd.DataFrame(rows)
    D.to_csv(out / "diffs.csv", index=False, float_format="%.6g")
    L += ["# Paired differences (A - B over the same pairs; 95% pair bootstrap)", "", "| scope | kind | A | B | pairs | change in success [CI] | change in worst-10% cost [CI] (minus is better) |",
          "|---|---|---|---|---|---|---|"]
    for r in D.itertuples():
        L.append(f"| {r.scope} | {r.kind} | {r.A} | {r.B} | {r.n_pairs} | {r.d_success:+.3f} [{r.d_success_lo:+.3f}, {r.d_success_hi:+.3f}] | "
                 f"{r.d_worst10:+.1f} [{r.d_worst10_lo:+.1f}, {r.d_worst10_hi:+.1f}] |")
    (out / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L)); print("INDEP_CHECK:", "PASS" if not bad else "FAIL " + "; ".join(bad))
    c = mg.cell_stats(allp)
    rows_f = [("det", "mean")] + [(h, s) for h in ("mix", "flow") for s in ("mean", "mean+std", "cvar0.25")]
    f = mg.fig_cells_at_p(c, 0.15, rows_f, title="p = 0.15, final: 200 pairs x 2 seeds per cell (95% CI)"); f.savefig(out / "figs/final_cells.png", dpi=200, bbox_inches="tight"); plt.close(f)
    dd = D[D.scope.str.startswith("all pairs")].drop_duplicates(["A", "B"])
    f = mg.fig_forest(dd, "d_success", "change in success, A − B (> 0: A better)", title="p = 0.15, final, paired differences"); f.savefig(out / "figs/final_forest_success.png", dpi=200, bbox_inches="tight"); plt.close(f)
    f = mg.fig_forest(dd, "d_worst10", "change in worst-10% cost, A − B (< 0: A better)", title="p = 0.15, final, paired differences"); f.savefig(out / "figs/final_forest_worst10.png", dpi=200, bbox_inches="tight"); plt.close(f)
    return int(bool(bad))




def fig_final(out="results/final-p015/figs/final_p015_cells"):
    """Two panels, 7 cells at p0.15 (200 pairs x 2 seeds, 95% pair-bootstrap CI): success and worst-10% cost; det's value as a dashed line."""
    old = pd.concat([mg.load(["runs/main-s0/grid"], [0]), mg.load(["runs/main-s1/grid"], [1])], ignore_index=True)
    new = mg.load(["runs/p015-more-pairs/grid"], [0, 1])
    df = pd.concat([old[old.p == 0.15], new], ignore_index=True)
    c = mg.cell_stats(df)
    order = [("det", "mean")] + [(h, s) for h in ("mix", "flow") for s in ("mean", "mean+std", "cvar0.25")]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (m, lab) in zip(axs, (("success", "success rate"), ("worst10", "worst-10% final cost (lower is better)"))):
        det = c[(c["head"] == "det")].iloc[0]
        ax.axhline(det[m], color=mg.HEAD_STYLE["det"]["color"], ls="--", lw=1.3, zorder=0, label="det (mean)")
        for i, (h, s) in enumerate(order):
            r = c[(c["head"] == h) & (c.score == s)].iloc[0]
            st = mg.HEAD_STYLE[h]
            ax.errorbar(i, r[m], yerr=[[r[m] - r[f"{m}_lo"]], [r[f"{m}_hi"] - r[m]]], color=st["color"], marker=st["marker"], ms=8,
                        capsize=3, elinewidth=1.5, mec="white", mew=1)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(["det"] + [f"{h}\n{s.replace('cvar0.25', 'CVaR')}" for h, s in order[1:]], fontsize=8.5)
        ax.set_ylabel(lab, fontsize=9, color=mg.INK2); mg._style(ax)
    axs[0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("p = 0.15, final: pairs 100-199 + 300-399, seeds 0 + 1 (400 episodes per cell; 95% pair-bootstrap CI)", fontsize=10.5, color=mg.INK)
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(f"{out}.{e}", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    rc = main()
    fig_final()
    raise SystemExit(rc)
