# ------------------------------------------------------------------------
# Copyright (c) 2026 AFARI-Model. All Rights Reserved.
# ------------------------------------------------------------------------
"""CUDA-event stopwatch for the forward, shared across the model and its decoders.

The Lightning profiler stops at ``training_step`` and cProfile cannot see into a CUDA stream,
so attributing the forward means putting events on the stream itself. Wall-clock timing around a
CUDA call measures how long the launch took, not the kernels.

Reading the events costs one synchronise per report, which is why nothing here runs unless
``CHAINFLOW_FORWARD_TIMING`` is set. When it is off, ``mark`` is a single global lookup.

    CHAINFLOW_FORWARD_TIMING=1 ... bash tools/run_profile_step.sh
"""

from __future__ import annotations

import logging
import os
from typing import List, Tuple

import torch

logger = logging.getLogger(__name__)

ENABLED = os.getenv("CHAINFLOW_FORWARD_TIMING", "0").lower() in {"1", "true", "yes", "y", "on"}

_marks: List[Tuple[str, "torch.cuda.Event"]] = []


def mark(name: str) -> None:
    """Close the interval ending here and label it ``name``."""
    if not ENABLED or not torch.cuda.is_available():
        return
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    _marks.append((name, event))


def report(rank_zero_only: bool = True) -> None:
    """Log every interval since the last report, then start over."""
    if not ENABLED or not _marks:
        return
    torch.cuda.synchronize()
    if not rank_zero_only or int(os.getenv("RANK", "0")) == 0:
        parts = [
            f"{name}={start.elapsed_time(end):.1f}"
            for (_, start), (name, end) in zip(_marks, _marks[1:])
        ]
        logger.info("FORWARD_TIMING ms %s", " ".join(parts))
    _marks.clear()
