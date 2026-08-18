# ------------------------------------------------------------------------
# Copyright (c) 2026 AFARI-Model. All Rights Reserved.
# ------------------------------------------------------------------------
"""How many CPUs this process may actually use.

Three different numbers disagree inside a container and picking the wrong one is silent:

- ``os.cpu_count()`` -- cores on the physical node (128 here). Always wrong in a pod.
- ``os.sched_getaffinity`` -- correct only when the pod is cpuset-pinned.
- the cgroup CFS quota -- what an rlaunch pod actually enforces. ``cpu.max = 7200000 100000``
  means 72 cores of throughput while affinity still reports all 128.

Reading affinity on a quota-limited pod overcounted by 1.8x, which oversubscribed the Ray PDM
scoring pool. Since a training step waits on the slowest sample, oversubscription lands on exactly
the tail it was meant to shorten, so take the minimum of whatever limits are present.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

CGROUP_V2_MAX = Path("/sys/fs/cgroup/cpu.max")
CGROUP_V1_QUOTA = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
CGROUP_V1_PERIOD = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")


def _cgroup_quota_cpus() -> int | None:
    """Cores allowed by the CFS quota, or None when unlimited or unreadable."""
    try:
        if CGROUP_V2_MAX.exists():
            quota_text, period_text = CGROUP_V2_MAX.read_text().split()
            if quota_text == "max":
                return None
            quota, period = int(quota_text), int(period_text)
        else:
            quota = int(CGROUP_V1_QUOTA.read_text())
            period = int(CGROUP_V1_PERIOD.read_text())
        if quota <= 0 or period <= 0:
            return None
        return max(1, quota // period)
    except (OSError, ValueError):
        return None


def available_cpu_count() -> int:
    """Cores usable by this process: the tightest of affinity and the cgroup CPU quota."""
    affinity = len(os.sched_getaffinity(0))
    quota = _cgroup_quota_cpus()
    if quota is None or quota >= affinity:
        return affinity
    logger.info("CPU budget %s (cgroup quota %s below affinity %s)", quota, quota, affinity)
    return quota
