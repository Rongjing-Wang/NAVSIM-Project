# ------------------------------------------------------------------------
# Copyright (c) 2026 AFARI-Model. All Rights Reserved.
# ------------------------------------------------------------------------
"""Answers what one shared Ray cluster would buy, from SCORE_TIMING lines in a training log.

Each rank runs its own Ray instance with total_cores // world_size CPUs, so a rank that drew a
slow scene cannot borrow idle cores from another, and DDP makes every step wait for the slowest
rank. The gap between the per-step max across ranks and the per-step mean is the part a shared,
load-balanced cluster could recover; the gap between that mean and total_work / total_cores is
the part that needs more tasks than there are cores.

    python tools/parse_score_balance.py exp/profile_score_balance.log
"""

from __future__ import annotations

import re
import statistics
import sys
from collections import defaultdict

LINE = re.compile(r"SCORE_TIMING rank=(\d+) call=(\d+) samples=(\d+) ms=([\d.]+)")


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2

    by_rank: dict[int, dict[int, float]] = defaultdict(dict)
    samples = 0
    with open(sys.argv[1], "r", errors="replace") as handle:
        for line in handle:
            match = LINE.search(line)
            if match:
                rank, call, samples_str, ms = match.groups()
                by_rank[int(rank)][int(call)] = float(ms)
                samples = int(samples_str)

    if not by_rank:
        print("no SCORE_TIMING lines found -- was CHAINFLOW_SCORE_TIMING=1 set?")
        return 1

    ranks = sorted(by_rank)
    print(f"ranks {ranks}, samples per call {samples}")
    print(f"{'rank':>5} {'calls':>6} {'mean':>8} {'p50':>8} {'p90':>8} {'max':>8}")
    for rank in ranks:
        values = sorted(by_rank[rank].values())
        p90 = values[min(len(values) - 1, int(0.9 * len(values)))]
        print(
            f"{rank:>5} {len(values):>6} {statistics.mean(values):>8.0f} "
            f"{statistics.median(values):>8.0f} {p90:>8.0f} {max(values):>8.0f}"
        )

    # Drop the first few calls: they include Ray worker startup and the first-touch of the
    # metric cache on JuiceFS, which no scheduling change can remove.
    common = sorted(set.intersection(*(set(by_rank[r]) for r in ranks)))
    steady = [c for c in common if c >= 5]
    if not steady:
        print("not enough overlapping calls to compare ranks")
        return 0

    step_max = [max(by_rank[r][c] for r in ranks) for c in steady]
    step_mean = [statistics.mean([by_rank[r][c] for r in ranks]) for c in steady]
    max_avg = statistics.mean(step_max)
    mean_avg = statistics.mean(step_mean)
    print()
    print(f"steady-state calls compared: {len(steady)}")
    print(f"  what the step actually waits for (max over ranks) : {max_avg:7.0f} ms")
    print(f"  what a perfectly balanced cluster would wait for  : {mean_avg:7.0f} ms")
    print(f"  recoverable by load balancing across ranks        : {max_avg - mean_avg:7.0f} ms "
          f"({100 * (max_avg - mean_avg) / max_avg:.0f}% of the wait)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
