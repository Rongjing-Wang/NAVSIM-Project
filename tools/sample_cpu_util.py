# ------------------------------------------------------------------------
# Copyright (c) 2026 AFARI-Model. All Rights Reserved.
# ------------------------------------------------------------------------
"""Samples how many CPU cores this pod is actually consuming and is allowed to consume.

The scoring numbers imply the whole pod only delivers ~24 cores of throughput: 8 ranks x 6
samples x 500 ms = 24 CPU-s of PDM scoring per step, finishing in ~1.0 s of wall clock. Whether
that is a ceiling or waste depends on the cgroup quota, which `nproc` and psutil do not report --
they show the host's 128 cores. usage_usec from the cgroup is the pod's own consumption, so
cores = d(usage_usec)/d(wall) is exactly what the pod gets.

    python tools/sample_cpu_util.py --interval 2 --duration 300
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

V2_STAT = Path("/sys/fs/cgroup/cpu.stat")
V2_MAX = Path("/sys/fs/cgroup/cpu.max")
V1_USAGE = Path("/sys/fs/cgroup/cpuacct/cpuacct.usage")
V1_QUOTA = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
V1_PERIOD = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")


def read_usage_seconds() -> float:
    if V2_STAT.exists():
        for line in V2_STAT.read_text().splitlines():
            if line.startswith("usage_usec"):
                return int(line.split()[1]) / 1e6
    if V1_USAGE.exists():
        return int(V1_USAGE.read_text().strip()) / 1e9
    raise RuntimeError("no cgroup cpu accounting found")


def read_quota_cores() -> str:
    if V2_MAX.exists():
        quota, period = V2_MAX.read_text().split()
        if quota == "max":
            return "unlimited"
        return f"{int(quota) / int(period):.1f} cores"
    if V1_QUOTA.exists() and V1_PERIOD.exists():
        quota = int(V1_QUOTA.read_text().strip())
        if quota <= 0:
            return "unlimited"
        return f"{quota / int(V1_PERIOD.read_text().strip()):.1f} cores"
    return "unknown"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--duration", type=float, default=300.0)
    args = parser.parse_args()

    print(f"cgroup cpu quota: {read_quota_cores()}")
    print(f"{'t(s)':>7} {'cores in use':>14}")

    samples = []
    start = time.time()
    prev_usage = read_usage_seconds()
    prev_wall = time.monotonic()
    while time.time() - start < args.duration:
        time.sleep(args.interval)
        usage = read_usage_seconds()
        wall = time.monotonic()
        cores = (usage - prev_usage) / (wall - prev_wall)
        prev_usage, prev_wall = usage, wall
        samples.append(cores)
        print(f"{time.time() - start:7.0f} {cores:14.1f}", flush=True)

    if samples:
        ordered = sorted(samples)
        print()
        print(
            f"cores in use: mean {sum(samples) / len(samples):.1f}, "
            f"p50 {ordered[len(ordered) // 2]:.1f}, max {ordered[-1]:.1f} "
            f"(quota {read_quota_cores()})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
