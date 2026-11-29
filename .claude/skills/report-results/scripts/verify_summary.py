#!/usr/bin/env python3
"""Independently re-verify an aggregate summary.csv against the raw episode logs.

Deliberately shares no code with aggregate.py and uses only the standard library, so a bug in
one is unlikely to be repeated in the other.

Usage:
    python verify_summary.py "runs/eval-*" [more globs] results/<exp-name>/summary.csv [--seeds 0[,1]]

(--seeds must match the one given to aggregate.py; it is also read from manifest.json next to
summary.csv when present. diffs.csv next to summary.csv is checked too.)

Hard checks (exit 1 on failure):
  - every episode has `pair`; same set of cells; same n, n_pairs and success count per cell
  - success_rate and worst-10% cost recomputed exactly (rel. tol 1e-9)
  - bootstrap CI contains the point estimate
  - PAIR BOOTSTRAP, recomputed here independently (random.Random, 4,000 resamples over pairs
    (pair_set, pair), all episodes of a drawn pair together): each success CI bound, and the CI
    width, within CI_TOL + 1/n of ours (Monte Carlo error ~0.005 at these sizes, plus one step of the
    1/n grid that success rates live on); worst-10% bounds within 5% of the cost scale. An
    episode-level bootstrap on cells with 2+ episodes per pair comes out too narrow and fails the
    width check.
  - diffs.csv (if present): per-pair-difference means recomputed exactly; d_success CI bounds within
    CI_TOL of an independent pair bootstrap
  - no duplicate (cell, seed, episode)
  - PushT kick rates: fired_rate and full_rate = sums of kicks_fired / kicks_full over sum(n_steps)
    recomputed exactly; full_rate CI contains its point estimate
Soft checks (warning only): bootstrap CI vs Wilson score interval differ by > 0.05; fired_rate more
than 3 binomial SEs from p (u_t ~ U[0,1) i.i.d. per step, so fired ~ Binomial(n_steps, p)).
"""
import csv
import glob
import json
import math
import os
import random
import sys

CELL = ["env", "p", "kick", "head", "cost", "alpha", "beta", "S", "n_euler"]
N_BOOT = 4000
CI_TOL = 0.015          # success-rate / d_success CI bounds (absolute)
CI_TOL_REL = 0.05       # worst-10% cost CI bounds: relative to the cost scale (max(|bound|, 1))


def percentile(sorted_vals, q):
    """Linear-interpolation percentile (numpy's default), q in [0, 100]."""
    if not sorted_vals:
        return float("nan")
    pos = (len(sorted_vals) - 1) * q / 100.0
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def pair_boot(groups, stat, rnd):
    """groups: list of per-pair episode lists. Returns (2.5, 97.5) percentiles of stat over pair resamples."""
    G = len(groups)
    vals = []
    for _ in range(N_BOOT):
        drawn = [groups[rnd.randrange(G)] for _ in range(G)]
        vals.append(stat(drawn))
    vals.sort()
    return percentile(vals, 2.5), percentile(vals, 97.5)


def succ_stat(drawn):
    n = sum(len(g) for g in drawn)
    return sum(ok for g in drawn for ok, _ in g) / n


def worst_stat(drawn):
    costs = sorted((c for g in drawn for _, c in g), reverse=True)
    k = max(1, math.ceil(0.1 * len(costs)))
    return sum(costs[:k]) / k


def canon(v):
    """Canonical text for a key value, so 0.15 / '0.15' / 1.5e-1 all match."""
    if v is None or v == "":
        return ""
    try:
        return repr(float(v))
    except (TypeError, ValueError):
        return str(v)


def wilson(successes, n, z=1.959963984540054):
    if n == 0:
        return (float("nan"), float("nan"))
    phat = successes / n
    denom = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return (centre - half, centre + half)


def close(a, b, rel=1e-9):
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


def main():
    argv = sys.argv[1:]
    seeds = None
    if "--seeds" in argv:
        i = argv.index("--seeds")
        seeds = {int(x) for x in argv[i + 1].split(",")}
        del argv[i:i + 2]
    if len(argv) < 2:
        sys.exit(__doc__)
    *patterns, summary_path = argv
    man_path = os.path.join(os.path.dirname(summary_path), "manifest.json")
    if seeds is None and os.path.isfile(man_path):
        s = json.load(open(man_path)).get("args", {}).get("seeds")
        if s:
            seeds = {int(x) for x in str(s).split(",")}

    with open(summary_path, newline="") as fh:
        summary = list(csv.DictReader(fh))
    by_seed = "seed" in (summary[0].keys() if summary else [])
    fields = CELL + (["seed"] if by_seed else [])

    files = []
    for pat in patterns:
        for m in glob.glob(pat):
            if os.path.isdir(m) and os.path.isfile(os.path.join(m, "episodes.jsonl")):
                files.append(os.path.join(m, "episodes.jsonl"))
            elif m.endswith(".jsonl"):
                files.append(m)
    files = sorted(set(files))

    raw = {}
    by_pair = {}      # cell key -> {pair id: [(success, cost), ...]}
    kicks = {}
    seen = set()
    problems = []
    for f in files:
        for line in open(f):
            if not line.strip():
                continue
            r = json.loads(line)
            if seeds is not None and int(r["seed"]) not in seeds:
                continue
            if "pair" not in r:
                problems.append(f"episode without `pair` in {f}: {canon(r.get('episode'))}")
                continue
            uniq = tuple(canon(r.get(k)) for k in CELL) + (canon(r["seed"]), canon(r["episode"]))
            if uniq in seen:
                problems.append(f"duplicate episode {uniq} in {f}")
            seen.add(uniq)
            key = tuple(canon(r.get(k)) for k in fields)
            raw.setdefault(key, []).append((bool(r["success"]), float(r["final_cost"])))
            pid = (str(r.get("pair_set")), canon(r["pair"]))
            by_pair.setdefault(key, {}).setdefault(pid, []).append((bool(r["success"]), float(r["final_cost"])))
            if all(r.get(k) is not None for k in ("n_steps", "kicks_fired", "kicks_full")):
                kick = kicks.setdefault(key, [0, 0, 0, float(r["p"])])
                kick[0] += int(r["n_steps"]); kick[1] += int(r["kicks_fired"]); kick[2] += int(r["kicks_full"])

    rows = {tuple(canon(row.get(k)) for k in fields): row for row in summary}

    if set(raw) != set(rows):
        problems.append(f"cell sets differ: only in raw {sorted(set(raw) - set(rows))}, "
                        f"only in summary {sorted(set(rows) - set(raw))}")

    warnings = []
    rnd = random.Random(20261129)
    print(f"{'cell':60s} {'n':>5s} {'pairs':>5s} {'succ%':>7s} {'wilson95':>17s} {'boot95 (ours | here)':>33s} {'worst10':>10s}  check")
    for key in sorted(set(raw) & set(rows)):
        eps = raw[key]
        row = rows[key]
        n = len(eps)
        s = sum(1 for ok, _ in eps if ok)
        rate = s / n
        costs = sorted((c for _, c in eps), reverse=True)
        k = max(1, math.ceil(0.1 * n))
        worst = sum(costs[:k]) / k
        wl, wh = wilson(s, n)
        bl, bh = float(row["success_lo"]), float(row["success_hi"])
        ok = True
        if int(row["n"]) != n or int(row["successes"]) != s:
            problems.append(f"{key}: n/successes {row['n']}/{row['successes']} vs raw {n}/{s}"); ok = False
        if not close(float(row["success_rate"]), rate):
            problems.append(f"{key}: success_rate {row['success_rate']} vs raw {rate}"); ok = False
        if int(row["worst10_k"]) != k or not close(float(row["worst10_cost"]), worst):
            problems.append(f"{key}: worst10 {row['worst10_cost']} (k={row['worst10_k']}) vs raw {worst} (k={k})"); ok = False
        if not (bl - 1e-12 <= rate <= bh + 1e-12):
            problems.append(f"{key}: bootstrap CI [{bl}, {bh}] excludes the point estimate {rate}"); ok = False
        groups = [by_pair[key][g] for g in sorted(by_pair[key])]
        if "n_pairs" not in row or int(row["n_pairs"]) != len(groups):
            problems.append(f"{key}: n_pairs {row.get('n_pairs')} vs raw {len(groups)}"); ok = False
        vl, vh = pair_boot(groups, succ_stat, rnd)
        tol = CI_TOL + 1.0 / n
        if abs(vl - bl) > tol or abs(vh - bh) > tol or abs((vh - vl) - (bh - bl)) > tol:
            problems.append(f"{key}: success CI [{bl:.4f}, {bh:.4f}] vs independent pair bootstrap "
                            f"[{vl:.4f}, {vh:.4f}] (tol {tol:.4f} on bounds and width)"); ok = False
        xl, xh = pair_boot(groups, worst_stat, rnd)
        wlo, whi = float(row["worst10_lo"]), float(row["worst10_hi"])
        if any(abs(a - b) > CI_TOL_REL * max(abs(b), 1.0) for a, b in ((wlo, xl), (whi, xh))):
            problems.append(f"{key}: worst10 CI [{wlo:.4g}, {whi:.4g}] vs independent [{xl:.4g}, {xh:.4g}]"); ok = False
        if abs(bl - wl) > 0.05 or abs(bh - wh) > 0.05:
            warnings.append(f"{key}: bootstrap [{bl:.3f},{bh:.3f}] vs Wilson [{wl:.3f},{wh:.3f}] (small n or rate near 0/1?)")
        if key in kicks:
            steps, fired, full, p = kicks[key]
            if not (close(float(row["fired_rate"]), fired / steps) and close(float(row["full_rate"]), full / steps)):
                problems.append(f"{key}: kick rates {row['fired_rate']}/{row['full_rate']} vs raw "
                                f"{fired / steps}/{full / steps}"); ok = False
            if not (float(row["full_rate_lo"]) - 1e-12 <= full / steps <= float(row["full_rate_hi"]) + 1e-12):
                problems.append(f"{key}: full_rate CI excludes its point estimate"); ok = False
            se = math.sqrt(p * (1 - p) / steps) if 0 < p < 1 else 0.0
            if abs(fired / steps - p) > 3 * se + 1e-12:
                warnings.append(f"{key}: fired_rate {fired / steps:.4f} is > 3 SE from p={p} (n_steps={steps})")
            print(f"    kicks: n_steps={steps} fired={fired} ({fired / steps:.4f}/step, p={p}) "
                  f"full={full} ({full / steps:.4f}/step, {full / max(fired, 1):.3f} of fired)")
        elif key and canon("pusht") == key[0]:
            problems.append(f"{key}: pusht cell without n_steps/kicks_fired/kicks_full"); ok = False
        label = "/".join(x for x in key if x)
        print(f"{label[:60]:60s} {n:5d} {len(groups):5d} {100*rate:7.1f} [{wl:.3f}, {wh:.3f}] "
              f"[{bl:.3f}, {bh:.3f}] | [{vl:.3f}, {vh:.3f}] {worst:10.4g}  {'ok' if ok else 'MISMATCH'}")

    # Paired differences (diffs.csv from aggregate.py --diff), recomputed from the raw logs.
    diffs_path = os.path.join(os.path.dirname(summary_path), "diffs.csv")
    n_diffs = 0
    if os.path.isfile(diffs_path) and not by_seed:
        for d in csv.DictReader(open(diffs_path, newline="")):
            n_diffs += 1
            fld = d["field"]
            ka = tuple(canon(x) for x in json.loads(d["cell_A"]))
            kb = tuple(canon(x) for x in json.loads(d["cell_B"]))
            base = {k: v for k, v in zip(CELL, ka) if k != fld}
            if ka not in by_pair or kb not in by_pair:
                problems.append(f"diff {fld} {d['A']}-{d['B']} {base}: cell missing in raw"); continue
            shared = sorted(set(by_pair[ka]) & set(by_pair[kb]))
            if int(d["n_pairs"]) != len(shared):
                problems.append(f"diff {fld} {d['A']}-{d['B']}: n_pairs {d['n_pairs']} vs raw {len(shared)}")
            ds = [sum(ok for ok, _ in by_pair[ka][g]) / len(by_pair[ka][g])
                  - sum(ok for ok, _ in by_pair[kb][g]) / len(by_pair[kb][g]) for g in shared]
            dc = [sum(c for _, c in by_pair[ka][g]) / len(by_pair[ka][g])
                  - sum(c for _, c in by_pair[kb][g]) / len(by_pair[kb][g]) for g in shared]
            if not (close(float(d["d_success"]), sum(ds) / len(ds)) and close(float(d["d_cost"]), sum(dc) / len(dc))):
                problems.append(f"diff {fld} {d['A']}-{d['B']} {base}: d_success/d_cost {d['d_success']}/{d['d_cost']} "
                                f"vs raw {sum(ds) / len(ds)}/{sum(dc) / len(dc)}")
            vl, vh = pair_boot([[x] for x in ds], lambda dr: sum(x[0] for x in dr) / len(dr), rnd)
            bl, bh = float(d["d_success_lo"]), float(d["d_success_hi"])
            tol = CI_TOL + 1.0 / len(shared)
            if abs(vl - bl) > tol or abs(vh - bh) > tol or abs((vh - vl) - (bh - bl)) > tol:
                problems.append(f"diff {fld} {d['A']}-{d['B']} {base}: d_success CI [{bl:.4f}, {bh:.4f}] vs "
                                f"independent [{vl:.4f}, {vh:.4f}]")
            if not (bl - 1e-12 <= float(d["d_success"]) <= bh + 1e-12):
                problems.append(f"diff {fld} {d['A']}-{d['B']} {base}: d_success CI excludes its estimate")

    for w in warnings:
        print("WARN", w)
    if problems:
        for p in problems:
            print("FAIL", p)
        print(f"VERIFY: FAIL ({len(problems)} problems) for {summary_path}")
        sys.exit(1)
    print(f"VERIFY: PASS - {len(raw)} cells, {sum(len(v) for v in raw.values())} episodes, {len(files)} files, "
          f"{n_diffs} paired differences; pair-bootstrap CIs reproduced (tol {CI_TOL} + 1/n)"
          + (f" (seeds {sorted(seeds)})" if seeds is not None else ""))


if __name__ == "__main__":
    main()
