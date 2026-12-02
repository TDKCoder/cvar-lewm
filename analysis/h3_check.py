"""Independent check of the H3 numbers (laptop): compares cvar/calibration/score.py's outputs
(runs/h3-score/*.json, *.csv) with a re-computation from analysis/h3_check_worker.py's raw per-item
samples (runs/h3-check/*.json).

    .venv-analysis/bin/python analysis/h3_check.py [--score runs/h3-score] [--check runs/h3-check] [--out results/h3/check]

Per (checkpoint, S):
 A. per item, seeds as score.py ("same"): ES (V-statistic, spec formula), truth-split ES, coverage,
    sd_pred, sd_true must equal score.py's CSV (float tolerance). Coverage, spreads and Spearman are
    recomputed here from the raw costs with separate code (own quantile-free order logic is not used:
    the interval is numpy's linear-interpolation quantile, as specified; Spearman by own average ranks).
 B. summary: mean ES, coverage, Spearman and their 95% bootstrap CIs over items (own resampler,
    B = 10,000, other RNG) vs score.py's JSON (point estimates exact; CIs within MC tolerance).
 C. Monte-Carlo variability: the same statistics with independent sampling noise ("alt" seeds).
 D. Reference values needed to read the numbers:
    - the unbiased (U-statistic) energy score and floor, next to the spec's V-statistic;
    - the coverage a perfectly calibrated model gets with S samples and this interval rule
      (exchangeability: simulated with S + 1 iid continuous draws, 200,000 trials), and empirically
      from the truth itself (16 true costs as the "prediction" for the other 16).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

fails: list[str] = []


def ok(name, cond):
    if not cond:
        fails.append(name)
    return "ok" if cond else "FAIL"


def avg_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    xs = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.max() == x.min() or y.max() == y.min():
        return float("nan")
    rx, ry = avg_ranks(x), avg_ranks(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return float((rx * ry).sum() / np.sqrt((rx * rx).sum() * (ry * ry).sum()))


def per_item(rec) -> pd.DataFrame:
    rows = []
    for it in rec["items"]:
        cp, ct = np.array(it["c_pred"]), np.array(it["c_true"])
        lo, hi = np.quantile(cp, 0.1), np.quantile(cp, 0.9)
        rows.append(dict(i=it["i"], es=it["es_v"], es_u=it["es_u"], ts=it["ts_v"], ts_u=it["ts_u"],
                         cover=float(np.mean((ct >= lo) & (ct <= hi))), sd_pred=float(cp.std()), sd_true=float(ct.std()),
                         cover_truth16=float(np.mean((ct[16:] >= np.quantile(ct[:16], 0.1)) & (ct[16:] <= np.quantile(ct[:16], 0.9))))))
    return pd.DataFrame(rows)


def boot_ci(df: pd.DataFrame, fn, B=10_000, seed=12345):
    rng = np.random.default_rng(seed)
    n = len(df)
    vals = np.array([fn(df.iloc[rng.integers(0, n, n)]) for _ in range(B)], float)
    vals = vals[~np.isnan(vals)]
    return (float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))) if len(vals) else (np.nan, np.nan)


def perfect_coverage(S: int, trials=200_000, seed=7) -> float:
    """P(Y in [q_0.1, q_0.9] of X_1..X_S) for X, Y iid continuous (numpy linear-interpolation quantiles)."""
    rng = np.random.default_rng(seed)
    X = rng.random((trials, S))
    Y = rng.random(trials)
    lo, hi = np.quantile(X, 0.1, axis=1), np.quantile(X, 0.9, axis=1)
    return float(np.mean((Y >= lo) & (Y <= hi)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", default="runs/h3-score")
    ap.add_argument("--check", default="runs/h3-check")
    ap.add_argument("--out", default=None)
    ap.add_argument("--B", type=int, default=10_000)
    a = ap.parse_args(argv)
    rows = []
    perfect = {}
    frames = {}
    pof = {}
    for f in sorted(Path(a.check).glob("*__same.json")):
        same = json.loads(f.read_text())
        alt = json.loads(Path(str(f).replace("__same.json", "__alt.json")).read_text())
        run, S = same["run"], same["S"]
        js, cs = Path(a.score) / f"{run}__S{S}.json", Path(a.score) / f"{run}__S{S}.csv"
        if not js.exists():
            print(f"{run} S={S}: no score.py output, skipped")
            continue
        sj, sc = json.loads(js.read_text()), pd.read_csv(cs)
        m, m_alt = per_item(same), per_item(alt)
        frames[(run, S)] = m
        pof[(run, S)] = float(same["p"])
        tag = f"{run} S={S}"
        print(f"\n== {tag} ({same['head']}, p={same['p']}, chosen epoch {same['chosen_epoch']}/{same['epochs_run']})")
        # A. per item
        for k_mine, k_sc in (("es", "es"), ("cover", "cover"), ("sd_pred", "sd_pred"), ("sd_true", "sd_true"), ("ts", "es_truth_split")):
            d = float(np.max(np.abs(m[k_mine].to_numpy() - sc[k_sc].to_numpy())))
            tol = 1e-3 * max(1.0, float(np.abs(sc[k_sc]).max()))
            print(f"  A per-item {k_mine:8s} max |mine - score.py| = {d:.2e}  {ok(f'{tag} A {k_mine}', d <= tol)}")
        # B. summaries
        my = dict(es=m.es.mean(), coverage=m.cover.mean(), spearman=spearman(m.sd_pred, m.sd_true),
                  spread_ratio=m.sd_pred.mean() / m.sd_true.mean() if m.sd_true.mean() > 0 else np.nan)
        cis = dict(es=boot_ci(m, lambda d: d.es.mean(), a.B), coverage=boot_ci(m, lambda d: d.cover.mean(), a.B),
                   spearman=boot_ci(m, lambda d: spearman(d.sd_pred, d.sd_true), a.B))
        for k in ("es", "coverage", "spearman", "spread_ratio"):
            v, sv = my[k], sj[k]
            same_pt = (np.isnan(v) and (sv is None or np.isnan(sv))) or abs(v - sv) < 1e-4 * max(1, abs(sv))
            line = f"  B {k:12s} mine {v:8.4f}   score.py {sv if sv is not None else float('nan'):8.4f}  {ok(f'{tag} B {k}', same_pt)}"
            if k in cis:
                lo, hi = cis[k]
                slo, shi = sj[f"{k}_ci"]
                w = (shi - slo) if (shi == shi and slo == slo) else 0
                ci_ok = (np.isnan(lo) and (slo is None or slo != slo)) or (abs(lo - slo) <= 0.1 * w + 1e-6 and abs(hi - shi) <= 0.1 * w + 1e-6)
                line += f"   CI mine [{lo:.3f}, {hi:.3f}] score.py [{slo:.3f}, {shi:.3f}] {ok(f'{tag} B {k} CI', ci_ok)}"
            print(line)
        # C. other noise seeds
        alt_s = dict(es=m_alt.es.mean(), coverage=m_alt.cover.mean(), spearman=spearman(m_alt.sd_pred, m_alt.sd_true))
        print(f"  C other sampling seeds: ES {alt_s['es']:.4f}, coverage {alt_s['coverage']:.4f}, Spearman {alt_s['spearman']:.4f}")
        # D. references
        if S not in perfect:
            perfect[S] = perfect_coverage(S) if S > 1 else 0.0
        print(f"  D ES (U-stat) {m.es_u.mean():.4f} vs V {m.es.mean():.4f}; floor V {m.ts.mean():.4f}, U {m.ts_u.mean():.4f}; "
              f"perfect-model coverage at S={S}: {perfect[S]:.4f} (truth 16-vs-16: {m.cover_truth16.mean():.4f}, perfect at 16: "
              f"{perfect.setdefault(16, perfect_coverage(16)):.4f})")
        rows.append(dict(run=run, head=same["head"], p=same["p"], S=S, chosen_epoch=same["chosen_epoch"], epochs_run=same["epochs_run"],
                         n_items=len(m), es=my["es"], es_lo=cis["es"][0], es_hi=cis["es"][1], es_u=m.es_u.mean(),
                         floor_v=m.ts.mean(), floor_u=m.ts_u.mean(),
                         coverage=my["coverage"], coverage_lo=cis["coverage"][0], coverage_hi=cis["coverage"][1],
                         coverage_perfect=perfect[S], spearman=my["spearman"], spearman_lo=cis["spearman"][0],
                         spearman_hi=cis["spearman"][1], spread_ratio=my["spread_ratio"],
                         alt_es=alt_s["es"], alt_coverage=alt_s["coverage"], alt_spearman=alt_s["spearman"]))
    res = pd.DataFrame(rows)
    # E. paired comparisons over the same items (bootstrap over items, one draw for both models)
    def short(run):
        return run.replace("train-p0.15-s0-es__", "").replace("train__", "main-s0:").replace("-p0.15-s0", "")
    det1 = [k for k in frames if "det" in k[0] and pof[k] == 0.15]
    comps = []
    for S in (32, 8):
        ks = {short(r): (r, s_) for (r, s_) in frames if s_ == S}
        for a_, b_ in (("mix", "flow"), ("main-s0:flow", "flow")):
            if a_ in ks and b_ in ks:
                comps.append((ks[a_], ks[b_]))
        for a_ in ("mix", "flow", "main-s0:flow"):
            if a_ in ks and det1:
                comps.append((ks[a_], det1[0]))
    # p = 0 and 0.05: the grid's own heads (main-s0): mix - flow, and each - det at the same p
    for p_ in (0.0, 0.05):
        for S in (32, 8):
            ks = {short(r).split("-p")[0]: (r, s_) for (r, s_) in frames if s_ == S and pof[(r, s_)] == p_}
            dk = [(r, s_) for (r, s_) in frames if pof[(r, s_)] == p_ and "det" in r]
            if "main-s0:mix" in ks and "main-s0:flow" in ks:
                comps.append((ks["main-s0:mix"], ks["main-s0:flow"]))
            for h in ("main-s0:mix", "main-s0:flow"):
                if h in ks and dk:
                    comps.append((ks[h], dk[0]))
    prow = []
    print("\nE. paired over the 62 items (A - B; 95% bootstrap CI over items)")
    for ka, kb in comps:
        A, Bf = frames[ka], frames[kb]
        rng = np.random.default_rng(99)
        n = len(A)
        idx = rng.integers(0, n, (a.B, n))
        d_es = A.es.to_numpy() - Bf.es.to_numpy()
        d_cov = A.cover.to_numpy() - Bf.cover.to_numpy()
        es_b, cov_b = d_es[idx].mean(1), d_cov[idx].mean(1)
        sp_b = np.array([spearman(A.sd_pred.to_numpy()[i], A.sd_true.to_numpy()[i]) - spearman(Bf.sd_pred.to_numpy()[i], Bf.sd_true.to_numpy()[i]) for i in idx[:2000]])
        sp_b = sp_b[~np.isnan(sp_b)]
        sp_pt = spearman(A.sd_pred, A.sd_true) - spearman(Bf.sd_pred, Bf.sd_true)
        q = lambda v: (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))) if len(v) else (np.nan, np.nan)
        r = dict(A=f"{short(ka[0])} S{ka[1]}", B=f"{short(kb[0])} S{kb[1]}", d_es=d_es.mean(), d_es_ci=q(es_b),
                 d_cov=d_cov.mean(), d_cov_ci=q(cov_b), d_spearman=sp_pt, d_spearman_ci=q(sp_b))
        prow.append(r)
        print(f"  {r['A']:>18s} - {r['B']:<12s} ES {r['d_es']:+.3f} [{r['d_es_ci'][0]:+.3f}, {r['d_es_ci'][1]:+.3f}]  "
              f"coverage {r['d_cov']:+.3f} [{r['d_cov_ci'][0]:+.3f}, {r['d_cov_ci'][1]:+.3f}]  "
              f"Spearman {r['d_spearman']:+.3f} [{r['d_spearman_ci'][0]:+.3f}, {r['d_spearman_ci'][1]:+.3f}]")
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        res.to_csv(Path(a.out) / "h3_check.csv", index=False, float_format="%.6g")
        pd.DataFrame(prow).to_csv(Path(a.out) / "h3_paired.csv", index=False, float_format="%.6g")
    print(f"\nH3_CHECK: {'PASS' if not fails else 'FAIL: ' + '; '.join(fails)}")
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
