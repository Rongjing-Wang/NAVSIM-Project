# ------------------------------------------------------------------------
# Copyright (c) 2026 AFARI-Model. All Rights Reserved.
# ------------------------------------------------------------------------
"""Aggregates the per-phase PDM scoring timings that Ray workers wrote during a training run.

Compares them against the standalone measurement (lzma 35 / transform 119 / simulate 78 /
score 268 ms), which was taken on 6 repeatedly re-read metric caches on an otherwise idle node.
Whatever grew between the two is what training actually pays for.

    python tools/parse_score_phases.py /tmp/navsim_score_phases
"""

from __future__ import annotations

import statistics
import sys
from pathlib import Path

PHASES = ("lzma", "transform", "simulate", "score")
STANDALONE = {"lzma": 35.4, "transform": 119.0, "simulate": 78.0, "score": 267.6}


def main() -> int:
    directory = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/navsim_score_phases")
    rows = []
    for path in sorted(directory.glob("*.csv")):
        for line in path.read_text(errors="replace").splitlines():
            parts = line.split(",")
            if len(parts) == 5:
                try:
                    rows.append([float(p) for p in parts])
                except ValueError:
                    continue

    if not rows:
        print(f"no timings under {directory} -- was CHAINFLOW_SCORE_PHASE_TIMING=1 set?")
        return 1

    # The first call in each worker pays module warm-up and a cold cache; drop the earliest
    # tenth so the comparison is against steady state rather than startup.
    rows = rows[len(rows) // 10 :]
    proposals = statistics.median(r[4] for r in rows)
    print(f"{len(rows)} scored samples, {proposals:.0f} proposals each, from {directory}")
    print(f"{'phase':>10} {'mean ms':>9} {'p50':>8} {'p90':>8} {'standalone':>11} {'ratio':>7}")

    total = 0.0
    for index, phase in enumerate(PHASES):
        values = sorted(r[index] * 1e3 for r in rows)
        mean = statistics.mean(values)
        total += mean
        p90 = values[min(len(values) - 1, int(0.9 * len(values)))]
        print(
            f"{phase:>10} {mean:>9.1f} {statistics.median(values):>8.1f} {p90:>8.1f} "
            f"{STANDALONE[phase]:>11.1f} {mean / STANDALONE[phase]:>6.2f}x"
        )

    print(f"{'TOTAL':>10} {total:>9.1f} {'':>8} {'':>8} {sum(STANDALONE.values()):>11.1f} "
          f"{total / sum(STANDALONE.values()):>6.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
