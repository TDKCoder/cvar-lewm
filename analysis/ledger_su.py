"""GPU ledger: running time and SU computed from the job logs (the SU dashboard was not usable). Laptop.

    python3 analysis/ledger_su.py            # prints the per-row values and the weekly total

Rate: 0.5 SU/h off-peak (01:00-16:00 Pacific), 1 SU/h otherwise (medium class), split at the boundaries.
Running time = pod launch (submit_at "Submitting job", else the ledger's submitted minute) -> the job's last log line
(env.txt "done" or SIGTERM). Idle = that end -> pod deletion (only where a log or note records the deletion); not in SU.
"""
from datetime import datetime, timedelta

FMT = "%Y-%m-%d %H:%M:%S"


def su(a: str, b: str) -> tuple[float, float]:
    """hours and SU between two Pacific times, split at 01:00 and 16:00."""
    t, end = datetime.strptime(a, FMT), datetime.strptime(b, FMT)
    h = s = 0.0
    while t < end:
        day = t.replace(hour=0, minute=0, second=0)
        bounds = [day + timedelta(hours=1), day + timedelta(hours=16), day + timedelta(days=1)]
        nxt = min([x for x in bounds if x > t] + [end])
        dh = (nxt - t).total_seconds() / 3600
        rate = 0.5 if 1 <= t.hour < 16 else 1.0
        h += dh; s += dh * rate; t = nxt
    return h, s


# (ledger submitted minute, job, run start, run end, idle end or None, source)
ROWS = [
    ("2026-11-13 18:46", "smoke-eval-pusht", "2026-11-13 18:46:00", "2026-11-13 18:59:24", None, "runs/phase0-gpu-eval-pusht/env.txt"),
    ("2026-11-29 04:50", "evict-test-eval-pusht", "2026-11-29 04:50:00", "2026-11-29 04:54:04", None, "runs/phase0-evict-test/env.txt (SIGTERM 04:54:02)"),
    ("2026-11-29 04:57", "evict-test-eval-pusht", "2026-11-29 04:57:00", "2026-11-29 05:03:30", None, "runs/phase0-evict-test/env.txt"),
    ("2026-11-29 13:14", "collect-main-grid", "2026-11-29 13:14:00", "2026-11-29 13:35:51", None, "jobs/logs/collect-main-grid.out"),
    ("2026-11-30 14:13", "train-heads-p015-s0", "2026-11-30 14:13:00", "2026-11-30 14:23:00", None, "runs/train-p0.15-s0/env.txt (SIGTERM 14:22:58)"),
    ("2026-11-30 15:28", "train-heads-p015-s0", "2026-11-30 15:28:00", "2026-11-30 16:04:57", "2026-11-30 18:05:00", "runs/train-p0.15-s0-es/env.txt; idle per decisions 2026-11-30"),
    ("2026-11-30 21:35", "ref-pretrained-pusht", "2026-11-30 21:35:18", "2026-11-30 21:41:29", "2026-11-30 21:44:26", "logs/submit_at-20261130-213504.log"),
    ("2026-12-01 01:05", "main-s0", "2026-12-01 01:05:20", "2026-12-01 08:59:19", "2026-12-01 16:10:00", "runs/main-s0/env.txt; deleted ~16:10 (ledger)"),
    ("2026-12-02 01:05", "ablate-p015", "2026-12-02 01:05:20", "2026-12-02 04:29:33", "2026-12-02 05:02:54", "runs/ablate-p015/env.txt; deleted before 05:02:54"),
    ("2026-12-02 05:03", "main-s1-lite", "2026-12-02 05:03:14", "2026-12-02 10:15:02", "2026-12-02 10:18:11", "logs/submit_at-20261202-050254.log"),
    ("2026-12-02 16:23", "spread-kappa", "2026-12-02 16:23:31", "2026-12-02 17:38:51", "2026-12-02 17:42:55", "logs/submit_at-20261202-162311.log"),
    ("2026-12-03 16:15", "p015-more-pairs", "2026-12-03 16:15:14", "2026-12-03 19:50:04", "2026-12-03 19:50:53", "logs/submit_at-20261203-161442.log"),
]
# no running container, or end unknown: (row, interval text, would-be SU interval)
INIT = [("2026-11-29 12:42", "collect-main-grid", "2026-11-29 12:42:00", "2026-11-29 13:10:00"),
        ("2026-11-30 13:14", "train-heads-p015-s0", "2026-11-30 13:14:00", "2026-11-30 13:24:00"),
        ("2026-11-30 13:24", "train-heads-p015-s0", "2026-11-30 13:24:00", "2026-11-30 14:07:00"),
        ("2026-11-30 14:07", "train-heads-p015-s0", "2026-11-30 14:07:00", "2026-11-30 14:13:00")]
REF_STALL = ("2026-11-30 18:14:00", "2026-11-30 18:27:00", "2026-11-30 19:39:00")  # launch, stall, runtime limit (85 min)

if __name__ == "__main__":
    wk0, wk1 = datetime(2026, 11, 30), datetime(2026, 12, 7)
    lo = hi = 0.0
    for sub, job, a, b, idle, src in ROWS:
        h, s = su(a, b)
        line = f"{sub} {job:22s} run {a[11:]}-{b[11:]} = {h:.2f} h, {s:.2f} SU"
        if idle:
            ih, isu = su(b, idle); line += f" | idle {b[11:16]}-{idle[11:16]} = {ih:.2f} h, would-be {isu:.2f} SU"
        print(line)
        if wk0 <= datetime.strptime(a, FMT) < wk1:
            lo += s; hi += s
    for sub, job, a, b in INIT:
        h, s = su(a, b); print(f"{sub} {job:22s} stuck in Init {a[11:16]}-{b[11:16]} (deleted before the next launch) = {h:.2f} h, would-be {s:.2f} SU")
    a, st, lim = REF_STALL
    h1, s1 = su(a, st); h2, s2 = su(a, lim)
    print(f"2026-11-30 18:14 ref-pretrained-pusht     run 18:14-18:27 (stall) at least = {h1:.2f} h, {s1:.2f} SU; at most to the 85-min limit 19:39 = {h2:.2f} h, {s2:.2f} SU")
    lo += s1; hi += s2
    print(f"WEEK Mon Nov 30 - Mon Dec 7, running time only: {lo:.2f} - {hi:.2f} SU")
