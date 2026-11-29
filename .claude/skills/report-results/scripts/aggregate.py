#!/usr/bin/env python3
"""Aggregate per-episode eval logs into per-cell metrics with pair-bootstrap CIs.

Usage:
    python aggregate.py "runs/eval-*" [more globs] --out results/<exp-name>
                        [--seeds 0[,1]] [--diff head --diff cost --diff p] [--by-seed]

Input: each matched run dir must contain episodes.jsonl (or pass .jsonl files directly).
Output (in --out): summary.csv, summary.md, kick_check.md, manifest.json; diffs.csv + diffs.md with --diff.

Resampling unit = the eval PAIR (spec section 5, approved 2026-11-14). The episodes of one pair (every
seed) share a start and goal, so they are not independent. A pair is (pair_set, pair). Every CI is a
95% percentile bootstrap over pairs: draw the G pairs of a cell with replacement, keep all episodes of
each drawn pair together, recompute the statistic (10,000 resamples, fixed seed; the stream for a cell
is seeded from (--seed, crc32 of the cell key), so adding cells never changes another cell's CI).
With one episode per pair this is the ordinary bootstrap over episodes.

Metrics per cell (cell = CELL_FIELDS, plus seed with --by-seed):
  success_rate   = sum_g s_g / sum_g n_g       (s_g successes, n_g episodes of pair g); pair-bootstrap CI
  wilson_lo/hi   = Wilson score interval, treats episodes as independent: a labeled REFERENCE, not the CI
  worst10_cost   = mean of the top ceil(tail * n) final costs (tail = 0.1); pair-bootstrap CI, with
                   k* = ceil(tail * n*) recomputed on each resample's episode count n*
  failure_rate   = 1 - success_rate;  mean_final_cost;  plan_time_mean (if logged)
  PushT kicks (n_steps, kicks_fired, kicks_full required when env == "pusht"):
    fired_rate = sum(kicks_fired) / sum(n_steps)   (u_t < p; policy-independent, should match p)
    full_rate  = sum(kicks_full)  / sum(n_steps)   (full-size kicks; depends on the policy)
    full_rate CI: pair bootstrap of the ratio of sums.
  Cross-head check -> kick_check.md: within each group of cells that differ only in `head`, the
  heads' full_rate CIs must overlap; otherwise the realized noise differs between heads, a confound
  for that comparison (printed as KICK-RATE MISMATCH, not a hard error).

Paired differences (--diff FIELD, repeatable): for every two cells A, B that differ only in FIELD,
over the pairs i present in both:
  d_i = (mean over pair i's episodes in A) - (same in B), for success and for final cost;
  d = mean_i d_i, 95% CI by bootstrapping the d_i over pairs.
  worst-10% difference = worst10(A) - worst10(B), CI by resampling the shared pairs jointly
  (the same drawn pairs in A and B).
  For --diff p, a p = 0 cell matches cells of any kick size (p = 0 episodes log kick = null), and two
  cells with different non-null kick sizes are never compared. diffs.csv records each side's full
  cell key (cell_A, cell_B as JSON lists in CELL_FIELDS order) for the verifier.
--seeds keeps only episodes with those seeds (e.g. --seeds 0 to pair the reference row's seed-0
episodes with the heads' seed 0, decision 2026-11-29).
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import math
import os
import sys
import time
import zlib
from collections import defaultdict
from itertools import combinations

import numpy as np

REQUIRED = ["env", "p", "head", "cost", "seed", "episode", "pair", "success", "final_cost"]
CELL_FIELDS = ["env", "p", "kick", "head", "cost", "alpha", "beta", "S", "n_euler"]  # kick: PushT kick size (None = n/a)
KICK_KEYS = ["n_steps", "kicks_fired", "kicks_full"]  # required for env == "pusht"
Z = 1.959963984540054


def find_inputs(patterns: list[str]) -> list[str]:
    files = []
    for pat in patterns:
        for m in sorted(glob.glob(pat)):
            if os.path.isdir(m):
                f = os.path.join(m, "episodes.jsonl")
                if os.path.isfile(f):
                    files.append(f)
            elif m.endswith(".jsonl"):
                files.append(m)
    return sorted(set(files))


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(files: list[str]) -> tuple[list[dict], list[dict]]:
    rows, manifest = [], []
    for f in files:
        n = 0
        with open(f) as fh:
            for lineno, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError as e:
                    sys.exit(f"ERROR {f}:{lineno}: bad JSON ({e})")
                missing = [k for k in REQUIRED if k not in r]
                if r.get("env") == "pusht":
                    missing += [k for k in KICK_KEYS if k not in r]
                if missing:
                    sys.exit(f"ERROR {f}:{lineno}: missing keys {missing}")
                r["_file"] = f
                rows.append(r)
                n += 1
        manifest.append({"path": f, "episodes": n, "sha256": sha256(f)})
    return rows, manifest


def pair_id(r: dict) -> tuple:
    return (r.get("pair_set"), r["pair"])


def fmt(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return format(v, ".10g")
    return str(v)


def cell_rng(seed: int, key: tuple) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32("|".join(fmt(x) for x in key).encode())])


def wilson(k: int, n: int) -> tuple[float, float]:
    s = k / n
    den = 1 + Z * Z / n
    c = (s + Z * Z / (2 * n)) / den
    h = Z * math.sqrt(s * (1 - s) / n + Z * Z / (4 * n * n)) / den
    return c - h, c + h


def pct_ci(boots: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    lo, hi = np.percentile(boots, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return float(lo), float(hi)


def worst_mean(costs: np.ndarray, tail: float) -> float:
    k = max(1, math.ceil(tail * len(costs)))
    return float(np.sort(costs)[-k:].mean())


class Groups:
    """Episodes of one cell grouped by pair, for the pair bootstrap."""

    def __init__(self, rs: list[dict]):
        by = defaultdict(list)
        for r in rs:
            by[pair_id(r)].append(r)
        self.ids = sorted(by, key=lambda t: tuple(fmt(x) for x in t))
        self.eps = [by[g] for g in self.ids]
        self.n = np.array([len(e) for e in self.eps], float)
        self.s = np.array([sum(1.0 for r in e if r["success"]) for e in self.eps])
        self.costs = [np.array([float(r["final_cost"]) for r in e]) for e in self.eps]
        self.balanced = len(set(self.n.tolist())) == 1

    def boot_worst(self, idx: np.ndarray, tail: float) -> np.ndarray:
        """worst-10% cost for each row of drawn pair indices idx (B x G)."""
        if self.balanced:
            m = int(self.n[0])
            mat = np.stack(self.costs)[idx].reshape(idx.shape[0], -1)  # B x (G m)
            k = max(1, math.ceil(tail * idx.shape[1] * m))
            return np.sort(mat, axis=1)[:, -k:].mean(axis=1)
        return np.array([worst_mean(np.concatenate([self.costs[g] for g in row]), tail) for row in idx])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("patterns", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--by-seed", action="store_true", help="keep seeds as separate cells")
    ap.add_argument("--seeds", default=None, help="comma list: keep only episodes with these seeds")
    ap.add_argument("--diff", action="append", default=[], choices=CELL_FIELDS,
                    help="paired differences between cells that differ only in this field (repeatable)")
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tail", type=float, default=0.1)
    args = ap.parse_args()

    files = find_inputs(args.patterns)
    if not files:
        sys.exit("ERROR: no episodes.jsonl found for " + " ".join(args.patterns))
    rows, manifest = load(files)
    n_loaded = len(rows)
    if args.seeds is not None:
        keep = {int(x) for x in args.seeds.split(",")}
        rows = [r for r in rows if int(r["seed"]) in keep]
        if not rows:
            sys.exit(f"ERROR: no episodes with seeds {sorted(keep)}")

    fields = CELL_FIELDS + (["seed"] if args.by_seed else [])

    # Duplicate (cell, seed, episode) = a resumed run re-logged an episode. Refuse to guess.
    seen, dups = {}, []
    for r in rows:
        key = tuple(r.get(k) for k in CELL_FIELDS) + (r["seed"], r["episode"])
        if key in seen:
            dups.append((key, seen[key], r["_file"]))
        seen[key] = r["_file"]
    if dups:
        for key, a, b in dups[:10]:
            print(f"DUPLICATE {key}: {a} and {b}", file=sys.stderr)
        sys.exit(f"ERROR: {len(dups)} duplicate episodes; fix the logs (resume bug?) before aggregating")

    cells = defaultdict(list)
    for r in rows:
        cells[tuple(r.get(k) for k in fields)].append(r)

    B = args.n_boot
    out_rows, groups_of = [], {}
    for key in sorted(cells, key=lambda t: tuple(fmt(x) for x in t)):
        rs = cells[key]
        gp = Groups(rs)
        groups_of[key] = gp
        G, n = len(gp.ids), len(rs)
        rng = cell_rng(args.seed, key)
        idx = rng.integers(0, G, size=(B, G))
        n_star = gp.n[idx].sum(axis=1)
        s_lo, s_hi = pct_ci(gp.s[idx].sum(axis=1) / n_star)
        cost = np.concatenate(gp.costs)
        k = max(1, math.ceil(args.tail * n))
        w_lo, w_hi = pct_ci(gp.boot_worst(idx, args.tail))
        wl, wh = wilson(int(gp.s.sum()), n)
        pts = [float(r["plan_time_s"]) for r in rs if r.get("plan_time_s") is not None]
        row = dict(zip(fields, key))
        row.update(
            n=n,
            n_pairs=G,
            n_seeds=len({r["seed"] for r in rs}),
            successes=int(gp.s.sum()),
            success_rate=float(gp.s.sum() / n),
            success_lo=s_lo,
            success_hi=s_hi,
            wilson_lo=wl,
            wilson_hi=wh,
            failure_rate=float(1 - gp.s.sum() / n),
            worst10_k=k,
            worst10_cost=worst_mean(cost, args.tail),
            worst10_lo=w_lo,
            worst10_hi=w_hi,
            mean_final_cost=float(cost.mean()),
            plan_time_mean=float(np.mean(pts)) if pts else None,
        )
        if all(r.get(kk) is not None for r in rs for kk in KICK_KEYS):
            steps = np.array([sum(float(r["n_steps"]) for r in e) for e in gp.eps])
            fired = np.array([sum(float(r["kicks_fired"]) for r in e) for e in gp.eps])
            full = np.array([sum(float(r["kicks_full"]) for r in e) for e in gp.eps])
            f_lo, f_hi = pct_ci(full[idx].sum(axis=1) / np.maximum(steps[idx].sum(axis=1), 1))
            row.update(n_steps=int(steps.sum()), kicks_fired=int(fired.sum()), kicks_full=int(full.sum()),
                       fired_rate=float(fired.sum() / steps.sum()), full_rate=float(full.sum() / steps.sum()),
                       full_rate_lo=f_lo, full_rate_hi=f_hi)
        else:
            row.update(n_steps=None, kicks_fired=None, kicks_full=None, fired_rate=None, full_rate=None,
                       full_rate_lo=None, full_rate_hi=None)
        out_rows.append(row)

    os.makedirs(args.out, exist_ok=True)
    cols = list(out_rows[0].keys())
    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in out_rows:
            w.writerow([fmt(r[c]) for c in cols])

    def pct(x):
        return f"{100 * x:.1f}"

    with open(os.path.join(args.out, "summary.md"), "w") as fh:
        head = list(fields) + ["n (pairs)", "success % [95% CI, pair bootstrap]", "Wilson (reference)",
                               "worst-10% cost [95% CI]", "plan s", "kicks/step: fired ; full [95% CI]"]
        fh.write("| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n")
        for r in out_rows:
            cells_txt = [fmt(r[f]) for f in fields] + [
                f"{r['n']} ({r['n_pairs']})",
                f"{pct(r['success_rate'])} [{pct(r['success_lo'])}, {pct(r['success_hi'])}]",
                f"[{pct(r['wilson_lo'])}, {pct(r['wilson_hi'])}]",
                f"{r['worst10_cost']:.4g} [{r['worst10_lo']:.4g}, {r['worst10_hi']:.4g}]",
                "" if r["plan_time_mean"] is None else f"{r['plan_time_mean']:.3g}",
                "" if r["full_rate"] is None else
                f"{r['fired_rate']:.4f} ; {r['full_rate']:.4f} [{r['full_rate_lo']:.4f}, {r['full_rate_hi']:.4f}]",
            ]
            fh.write("| " + " | ".join(cells_txt) + " |\n")
        fh.write("\nCIs: 95% percentile bootstrap over eval pairs (all episodes of a pair resampled together), "
                 f"{B:,} resamples. Wilson treats episodes as independent; shown for reference only.\n")

    # Paired differences between cells that differ only in one field.
    diff_rows = []
    kick_i, p_i = fields.index("kick"), fields.index("p")

    def comparable(fld, ka, kb):
        fi = fields.index(fld)
        if ka[fi] == kb[fi]:
            return False
        for i in range(len(fields)):
            if i == fi or ka[i] == kb[i]:
                continue
            if fld == "p" and i == kick_i and (ka[p_i] == 0 or kb[p_i] == 0):
                continue  # p = 0 has no kick size
            return False
        return True

    for fld in args.diff:
        fi = fields.index(fld)
        keys_sorted = sorted(groups_of, key=lambda t: tuple(fmt(x) for x in t))
        for ka, kb in combinations(keys_sorted, 2):
            if not comparable(fld, ka, kb):
                continue
            if fmt(ka[fi]) > fmt(kb[fi]):
                ka, kb = kb, ka
            rest = tuple(ka[i] if ka[i] is not None else kb[i] for i in range(len(fields)) if i != fi)
            if True:
                ga, gb = groups_of[ka], groups_of[kb]
                shared = sorted(set(ga.ids) & set(gb.ids), key=lambda t: tuple(fmt(x) for x in t))
                if not shared:
                    continue
                ia = [ga.ids.index(g) for g in shared]
                ib = [gb.ids.index(g) for g in shared]
                ds = (ga.s[ia] / ga.n[ia]) - (gb.s[ib] / gb.n[ib])
                dc = np.array([ga.costs[a].mean() - gb.costs[b].mean() for a, b in zip(ia, ib)])
                rng = cell_rng(args.seed, ("diff", fld) + ka + kb)
                idx = rng.integers(0, len(shared), size=(B, len(shared)))
                sub_a = [ga.costs[a] for a in ia]
                sub_b = [gb.costs[b] for b in ib]
                wa = np.array([worst_mean(np.concatenate([sub_a[j] for j in row]), args.tail) for row in idx]) \
                    if not (ga.balanced and gb.balanced) else None
                if wa is None:
                    ma = np.stack(sub_a)[idx].reshape(B, -1)
                    mb = np.stack(sub_b)[idx].reshape(B, -1)
                    ka_, kb_ = (max(1, math.ceil(args.tail * m.shape[1])) for m in (ma, mb))
                    wd = np.sort(ma, axis=1)[:, -ka_:].mean(axis=1) - np.sort(mb, axis=1)[:, -kb_:].mean(axis=1)
                else:
                    wb = np.array([worst_mean(np.concatenate([sub_b[j] for j in row]), args.tail) for row in idx])
                    wd = wa - wb
                w_point = worst_mean(np.concatenate(sub_a), args.tail) - worst_mean(np.concatenate(sub_b), args.tail)
                d = dict(field=fld, A=fmt(ka[fi]), B=fmt(kb[fi]),
                         cell_A=json.dumps(list(ka)), cell_B=json.dumps(list(kb)),
                         **{f: v for f, v in zip([f for i, f in enumerate(fields) if i != fi], rest)},
                         n_pairs=len(shared),
                         d_success=float(ds.mean()), d_success_lo=pct_ci(ds[idx].mean(axis=1))[0],
                         d_success_hi=pct_ci(ds[idx].mean(axis=1))[1],
                         d_cost=float(dc.mean()), d_cost_lo=pct_ci(dc[idx].mean(axis=1))[0],
                         d_cost_hi=pct_ci(dc[idx].mean(axis=1))[1],
                         d_worst10=w_point, d_worst10_lo=pct_ci(wd)[0], d_worst10_hi=pct_ci(wd)[1])
                diff_rows.append(d)
    if args.diff:
        dcols = ["field", "A", "B"] + [f for f in fields] + ["cell_A", "cell_B", "n_pairs", "d_success", "d_success_lo", "d_success_hi",
                                                             "d_cost", "d_cost_lo", "d_cost_hi",
                                                             "d_worst10", "d_worst10_lo", "d_worst10_hi"]
        with open(os.path.join(args.out, "diffs.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(dcols)
            for d in diff_rows:
                w.writerow([fmt(d.get(c)) for c in dcols])
        with open(os.path.join(args.out, "diffs.md"), "w") as fh:
            fh.write("Paired differences A - B over shared eval pairs (d_i = mean of pair i's episodes in A minus the "
                     "same in B; 95% CI by bootstrap over pairs; worst-10% by joint resampling of the shared pairs).\n\n")
            fh.write("| field | A - B | rest of cell | pairs | success d [95% CI] | final cost d [95% CI] | "
                     "worst-10% d [95% CI] |\n|---|---|---|---|---|---|---|\n")
            for d in diff_rows:
                rest = "/".join(fmt(d.get(f)) for f in fields if f != d["field"] and d.get(f) is not None)
                fh.write(f"| {d['field']} | {d['A']} - {d['B']} | {rest} | {d['n_pairs']} | "
                         f"{d['d_success']:+.3f} [{d['d_success_lo']:+.3f}, {d['d_success_hi']:+.3f}] | "
                         f"{d['d_cost']:+.4g} [{d['d_cost_lo']:+.4g}, {d['d_cost_hi']:+.4g}] | "
                         f"{d['d_worst10']:+.4g} [{d['d_worst10_lo']:+.4g}, {d['d_worst10_hi']:+.4g}] |\n")

    # Cross-head comparability of the realized (full-size) kick rate.
    head_i = fields.index("head")
    hgroups = defaultdict(list)
    for r in out_rows:
        if r["full_rate"] is not None:
            hgroups[tuple(r[f] for i, f in enumerate(fields) if i != head_i)].append(r)
    lines = ["| cell without head | head: full_rate [95% CI] | max/min | CIs overlap |", "|---|---|---|---|"]
    mismatches = 0
    for g, rs in sorted(hgroups.items(), key=lambda kv: tuple(fmt(x) for x in kv[0])):
        if len({r["head"] for r in rs}) < 2:
            continue
        overlap = max(r["full_rate_lo"] for r in rs) <= min(r["full_rate_hi"] for r in rs)
        rates = [r["full_rate"] for r in rs]
        ratio = max(rates) / min(rates) if min(rates) > 0 else (1.0 if max(rates) == 0 else float("inf"))
        mismatches += not overlap
        lines.append("| " + "/".join(fmt(x) for x in g if x is not None) + " | "
                     + "; ".join(f"{r['head']}: {r['full_rate']:.4f} [{r['full_rate_lo']:.4f}, {r['full_rate_hi']:.4f}]"
                                 for r in rs) + f" | {ratio:.3g} | {'yes' if overlap else 'NO'} |")
    with open(os.path.join(args.out, "kick_check.md"), "w") as fh:
        fh.write("Realized full-size kick rate per step, compared across heads (cells differing only in head).\n\n")
        fh.write("\n".join(lines) + "\n")

    with open(os.path.join(args.out, "manifest.json"), "w") as fh:
        json.dump(
            {
                "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "args": vars(args),
                "ci_method": "percentile bootstrap over eval pairs (pair_set, pair); per-cell stream "
                             "default_rng([seed, crc32(cell key)])",
                "numpy": np.__version__,
                "inputs": manifest,
                "episodes_loaded": n_loaded,
                "total_episodes": len(rows),
                "cells": len(out_rows),
                "diffs": len(diff_rows),
            },
            fh,
            indent=2,
        )

    print(f"{len(rows)} episodes (of {n_loaded} loaded) from {len(files)} files -> {len(out_rows)} cells")
    print(open(os.path.join(args.out, "summary.md")).read())
    if args.diff:
        print(open(os.path.join(args.out, "diffs.md")).read())
    if len(lines) > 2:
        print(open(os.path.join(args.out, "kick_check.md")).read())
    if mismatches:
        print(f"KICK-RATE MISMATCH: {mismatches} group(s) where heads' full-size kick-rate CIs don't overlap "
              f"(see kick_check.md); the heads faced different realized noise there")
    print(f"wrote {args.out}/summary.csv, summary.md, kick_check.md, manifest.json"
          + (", diffs.csv, diffs.md" if args.diff else ""))


if __name__ == "__main__":
    main()
