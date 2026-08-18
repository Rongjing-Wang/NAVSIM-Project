"""
Offline: is the frozen selector actually wrong, or is `selector_hit` just tie-breaking noise?

`selector_hit` = 0.023 looks catastrophic, but it compares argmax *indices*. If many of the 64
proposals score identically at the top, missing the exact index costs nothing, and a ranking loss
has nothing to learn. So the question this answers is which of two worlds we are in:

  A. the selector's ranking is fine and `oracle_gap` is top-1 jitter over near-ties
     -> a selector objective cannot recover 0.0195; the proposal pool is the binding constraint
  B. the selector's ranking is genuinely bad
     -> the gap is reachable, put the selector in the Stage 3 loss

Reads the pkl the noise-group / oracle diagnostic already dumps -- no GPU, no re-run.

  python tools/analyze_selector_gap.py <path>/<ts>_proposal_scores.pkl
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Dict

import numpy as np


def _rankdata(values: np.ndarray) -> np.ndarray:
    """Average-rank of each element. Ties must share a rank or Spearman is meaningless here: the
    top of `true_scores` is full of exact ties."""
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_values = values[order]
    start = 0
    for stop in range(1, len(values) + 1):
        if stop == len(values) or sorted_values[stop] != sorted_values[start]:
            ranks[order[start:stop]] = 0.5 * (start + stop - 1)
            start = stop
    return ranks


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = _rankdata(a), _rankdata(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = np.sqrt((ra**2).sum() * (rb**2).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else np.nan


_SUBSCORE_NAMES = (
    "no_at_fault_collisions",
    "drivable_area_compliance",
    "ego_progress",
    "time_to_collision_within_bound",
    "comfort",
    "driving_direction_compliance",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("pkl", type=Path)
    parser.add_argument("--tie-eps", type=float, default=1e-6)
    args = parser.parse_args()

    with open(args.pkl, "rb") as handle:
        data: Dict[str, Dict[str, np.ndarray]] = pickle.load(handle)

    num_modes = len(next(iter(data.values()))["true_scores"])
    topk_grid = [1, 2, 3, 5, 8, 16, 32, num_modes]

    selected, oracle, topk_best = [], [], {k: [] for k in topk_grid}
    spearman, tie_frac, at_oracle, mean_pool = [], [], [], []
    sub_selected, sub_oracle = [], []

    for record in data.values():
        true = record["true_scores"].astype(np.float64)
        logits = record["proposal_logits"].astype(np.float64)
        order = np.argsort(-logits, kind="stable")
        sel = int(order[0])

        selected.append(true[sel])
        oracle.append(true.max())
        mean_pool.append(true.mean())
        for k in topk_grid:
            topk_best[k].append(true[order[:k]].max())

        spearman.append(_spearman(logits, true))
        tie_frac.append(float((true >= true.max() - args.tie_eps).mean()))
        at_oracle.append(float(true[sel] >= true.max() - args.tie_eps))

        subs = record["true_subscores"].astype(np.float64)
        sub_selected.append(subs[sel])
        sub_oracle.append(subs[int(np.argmax(true))])

    selected = np.array(selected)
    oracle = np.array(oracle)
    gap = oracle - selected
    n = len(selected)

    print(f"tokens={n}  modes={num_modes}  pkl={args.pkl.name}\n")

    print("=== 1. selected vs oracle ===")
    print(f"  selected mean          {selected.mean():.6f}")
    print(f"  oracle   mean          {oracle.mean():.6f}")
    print(f"  oracle_gap mean        {gap.mean():.6f}")
    print(f"  pool mean              {np.mean(mean_pool):.6f}")
    print(f"  selected==oracle score {np.mean(at_oracle):.4f}   <- score-level hit, not index-level")
    print(f"  modes tied at oracle   {np.mean(tie_frac):.4f} of {num_modes} "
          f"(= {np.mean(tie_frac) * num_modes:.1f} modes)")
    print(f"  -> random pick among the tied would hit {np.mean(tie_frac):.4f}; "
          f"index-level selector_hit was 0.023\n")

    print("=== 2. best-of-top-k by logits (how deep is the answer) ===")
    for k in topk_grid:
        best = np.mean(topk_best[k])
        print(f"  k={k:<3d} {best:.6f}   recovers {(best - selected.mean()) / gap.mean():6.1%} of the gap")
    print()

    print("=== 3. ranking quality ===")
    sp = np.array(spearman)
    print(f"  Spearman(logits, true) mean {np.nanmean(sp):.4f}  median {np.nanmedian(sp):.4f}")
    print(f"  fraction of tokens with Spearman < 0   {np.mean(sp < 0):.4f}")
    print(f"  fraction with Spearman > 0.5           {np.mean(sp > 0.5):.4f}\n")

    print("=== 4. is the gap spread or concentrated ===")
    print(f"  tokens with gap == 0            {np.mean(gap <= args.tie_eps):.4f}")
    for q in (50, 75, 90, 95, 99):
        print(f"  gap p{q:<2d}                       {np.percentile(gap, q):.6f}")
    worst = np.sort(gap)[::-1]
    for frac in (0.01, 0.05, 0.10, 0.25):
        cut = max(1, int(round(frac * n)))
        print(f"  worst {frac:>5.0%} of tokens hold        {worst[:cut].sum() / gap.sum():6.1%} of total gap")
    print()

    print("=== 5. what the oracle wins on (oracle - selected, per sub-metric) ===")
    delta = np.mean(np.array(sub_oracle) - np.array(sub_selected), axis=0)
    for name, value in sorted(zip(_SUBSCORE_NAMES, delta), key=lambda kv: -abs(kv[1])):
        print(f"  {name:<32s} {value:+.6f}")


if __name__ == "__main__":
    main()
