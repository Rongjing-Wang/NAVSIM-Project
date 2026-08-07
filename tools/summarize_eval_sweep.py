#!/usr/bin/env python3
"""Collect the average row of every PDM eval csv under a directory into one table.

Used to pick the best epoch after tools/run_eval_sweep.sh has evaluated a
training run's checkpoints.
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

COLUMNS = [
    ("score", "score"),
    ("no_at_fault_collisions", "noc"),
    ("drivable_area_compliance", "dac"),
    ("ego_progress", "prog"),
    ("time_to_collision_within_bound", "ttc"),
    ("comfort", "comf"),
    ("driving_direction_compliance", "ddc"),
]

# Directory names come from the eval script's sanitize_path_component(), e.g.
# "epoch-epoch-24-step-step-53781", or plain "last" for last.ckpt.
EPOCH_RE = re.compile(r"epoch-epoch-(\d+)-")


def read_average(eval_dir: Path) -> Optional[Tuple[Dict[str, str], int]]:
    csv_paths = sorted(eval_dir.glob("*.csv"))
    if not csv_paths:
        return None
    # Newest csv wins if a checkpoint was evaluated more than once.
    with open(csv_paths[-1], newline="") as f:
        rows = list(csv.DictReader(f))
    average = next((row for row in rows if row["token"] == "average"), None)
    if average is None:
        return None
    return average, len(rows) - 1


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: {Path(sys.argv[0]).name} <eval_root>")
    eval_root = Path(sys.argv[1])
    if not eval_root.is_dir():
        raise SystemExit(f"not a directory: {eval_root}")

    entries: List[Tuple[float, str, Dict[str, str], int]] = []
    for sub in sorted(eval_root.iterdir()):
        if not sub.is_dir():
            continue
        result = read_average(sub)
        if result is None:
            continue
        average, n_tokens = result
        match = EPOCH_RE.search(sub.name)
        label = f"epoch {int(match.group(1)):2d}" if match else sub.name
        entries.append((float(average["score"]), label, average, n_tokens))

    if not entries:
        raise SystemExit(f"no eval csv found under {eval_root}")

    # Epoch order reads like a training curve; the winner is called out below.
    entries.sort(key=lambda item: item[1])

    header = f"{'ckpt':10s} " + " ".join(f"{short:>6s}" for _, short in COLUMNS) + f" {'tokens':>7s}"
    print(header)
    print("-" * len(header))
    for _, label, average, n_tokens in entries:
        cells = " ".join(f"{float(average[col]):6.4f}" for col, _ in COLUMNS)
        print(f"{label:10s} {cells} {n_tokens:7d}")

    best_score, best_label, _, _ = max(entries, key=lambda item: item[0])
    print("-" * len(header))
    print(f"best: {best_label}  score={best_score:.6f}")


if __name__ == "__main__":
    main()
