#!/usr/bin/env python
# ------------------------------------------------------------------------
# Copyright (c) 2026 AFARI-Model. All Rights Reserved.
# ------------------------------------------------------------------------
"""
Zero-cost ceiling for the scorer's six argmax weights: re-rank the 64 proposals under a different
`agent.config.{noc,dac,ddc,ttc,ep,comfort}` and read off the deployed score. No GPU, no retraining.

Why it is exact rather than a proxy. The deployed trajectory is `proposals[argmax(pdm_score)]` and

    pdm_score = noc*log(p_noc) + dac*log(p_dac) + ddc*log(p_ddc)
                + log(ttc*p_ttc + ep*p_ep + comfort*p_comfort)

(`ScoreDecoder._compute_pdm_score`), whose inputs the oracle diagnostic dumps as `pred_subprobs`
alongside every proposal's simulated `true_scores`. So a re-ranking is a table lookup, and the
assert below refuses to report anything until the recomputed `pdm_score` matches the dumped one.

These six weights are inference-time only: `final_score_loss` fits the heads with its own per-metric
BCEs and never reads them. So a gain measured here is available from a hydra override, not a retrain.

The in-sample row is an UPPER BOUND -- the weight is chosen on the same scenes it is scored on.
`--split-half` fits on one half and scores the other, both directions; that mean is the number to
act on. More free parameters raise the in-sample row and not the held-out one, which is the point of
scanning one weight at a time before the joint grid.

    python tools/analyze_score_weights.py <path>/<ts>_proposal_scores.pkl
    python tools/analyze_score_weights.py <pkl> --split-half
    python tools/analyze_score_weights.py <pkl> --joint noc ttc ep --split-half
"""

from __future__ import annotations

import argparse
import itertools
import pickle
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

# `pred_subprobs` column order, from SUBSCORE_HEAD_ORDER in agent_lightning_module.py.
NOC, DAC, EP, TTC, COMFORT, DDC = range(6)
# Weight vector order, and the `chainflow_vla_stage2.yaml` defaults. Verified against the dumped
# `proposal_logits` below rather than trusted.
WEIGHT_NAMES = ("noc", "dac", "ddc", "ttc", "ep", "comfort")
WEIGHT_COLUMN = {"noc": NOC, "dac": DAC, "ddc": DDC, "ttc": TTC, "ep": EP, "comfort": COMFORT}
DEFAULT_WEIGHTS = np.array([1.0, 1.0, 0.0, 5.0, 5.0, 2.0])
GRID = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0)


def _pdm_score(weights: np.ndarray, probs: np.ndarray) -> np.ndarray:
    return (
        weights[0] * np.log(probs[..., NOC])
        + weights[1] * np.log(probs[..., DAC])
        + weights[2] * np.log(probs[..., DDC])
        + np.log(
            weights[3] * probs[..., TTC]
            + weights[4] * probs[..., EP]
            + weights[5] * probs[..., COMFORT]
        )
    )


def _deployed(weights: np.ndarray, probs: np.ndarray, true_scores: np.ndarray) -> np.ndarray:
    chosen = np.argmax(_pdm_score(weights, probs), axis=-1)
    return np.take_along_axis(true_scores, chosen[:, None], axis=1)[:, 0]


def _candidates(names: Sequence[str]) -> List[np.ndarray]:
    out = []
    for values in itertools.product(GRID, repeat=len(names)):
        weights = DEFAULT_WEIGHTS.copy()
        for name, value in zip(names, values):
            weights[WEIGHT_NAMES.index(name)] = value
        # The inner log needs a positive argument; all three of its weights at zero is not a scorer.
        if weights[3] + weights[4] + weights[5] > 0.0:
            out.append(weights)
    return out


def _best(names: Sequence[str], probs: np.ndarray, true_scores: np.ndarray) -> Tuple[np.ndarray, float]:
    best_weights, best_value = DEFAULT_WEIGHTS, float(_deployed(DEFAULT_WEIGHTS, probs, true_scores).mean())
    for weights in _candidates(names):
        value = float(_deployed(weights, probs, true_scores).mean())
        if value > best_value:
            best_weights, best_value = weights, value
    return best_weights, best_value


def _describe(weights: np.ndarray) -> str:
    return " ".join(
        f"{name}={weights[index]:g}"
        for index, name in enumerate(WEIGHT_NAMES)
        if weights[index] != DEFAULT_WEIGHTS[index]
    ) or "(defaults)"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("pkl", type=Path)
    parser.add_argument("--joint", nargs="+", metavar="WEIGHT", default=None,
                        help="search these weights together instead of one at a time")
    parser.add_argument("--split-half", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with open(args.pkl, "rb") as handle:
        data: Dict[str, Dict[str, np.ndarray]] = pickle.load(handle)

    probs = np.stack([r["pred_subprobs"].astype(np.float64) for r in data.values()])
    true_scores = np.stack([r["true_scores"].astype(np.float64) for r in data.values()])
    dumped = np.stack([r["proposal_logits"].astype(np.float64) for r in data.values()])

    error = float(np.abs(_pdm_score(DEFAULT_WEIGHTS, probs) - dumped).max())
    assert error < 1e-4, (
        f"recomputed pdm_score differs from the dump by {error:.3g}: DEFAULT_WEIGHTS or the column "
        "order no longer matches the checkpoint's config."
    )

    baseline = _deployed(DEFAULT_WEIGHTS, probs, true_scores)
    print(f"{len(data)} scenes x {probs.shape[1]} proposals; pdm_score reproduced to {error:.2g}")
    print(f"baseline {baseline.mean():.6f} at {' '.join(f'{n}={w:g}' for n, w in zip(WEIGHT_NAMES, DEFAULT_WEIGHTS))}")
    print(f"oracle-of-{probs.shape[1]} {true_scores.max(axis=1).mean():.6f}\n")

    searches = [args.joint] if args.joint else [[name] for name in WEIGHT_NAMES]
    header = f"{'searched':<22}{'best':<26}{'score':>10}{'delta':>10}{'t':>7}"
    print(header)
    print("-" * len(header))
    for names in searches:
        weights, value = _best(names, probs, true_scores)
        difference = _deployed(weights, probs, true_scores) - baseline
        # Paired over scenes: both rankings choose from the same 64 proposals, so the unpaired SE of
        # a ~0.002 delta would be far too wide to resolve it.
        std_error = difference.std(ddof=1) / np.sqrt(len(difference))
        t_stat = difference.mean() / std_error if std_error > 0 else np.nan
        print(f"{','.join(names):<22}{_describe(weights):<26}{value:>10.6f}"
              f"{difference.mean():>+10.6f}{t_stat:>7.2f}")

    if args.split_half:
        print("\nsplit-half: weights fitted on one half, scored on the other")
        order = np.random.default_rng(args.seed).permutation(len(probs))
        halves = (order[: len(order) // 2], order[len(order) // 2 :])
        for names in searches:
            gains: List[float] = []
            for fit, score in (halves, halves[::-1]):
                weights, _ = _best(names, probs[fit], true_scores[fit])
                gain = float(
                    _deployed(weights, probs[score], true_scores[score]).mean()
                    - _deployed(DEFAULT_WEIGHTS, probs[score], true_scores[score]).mean()
                )
                gains.append(gain)
                print(f"  {','.join(names):<22}{_describe(weights):<26}held-out {gain:>+.6f}")
            print(f"  {','.join(names):<22}{'':<26}    mean {np.mean(gains):>+.6f}")


if __name__ == "__main__":
    main()
