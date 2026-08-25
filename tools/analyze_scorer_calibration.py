#!/usr/bin/env python
# ------------------------------------------------------------------------
# Copyright (c) 2026 AFARI-Model. All Rights Reserved.
# ------------------------------------------------------------------------
"""
Offline: does the scorer already know where the obstacles are?

This prices the "turn on perception supervision" direction before paying for a Stage 2 retrain.
`agent_pred` / `area_pred` are auxiliary heads whose whole claim is that the score tokens do not
currently encode obstacle geometry. If the six PDM heads already predict noc / dac / ttc accurately
over all 64 proposals, the representation is not the binding constraint and the auxiliary heads can
only help by changing what the *generator* proposes -- an effect this measurement cannot see.

MAE alone is not the verdict, because these labels are heavily one-sided: predicting 1.0 everywhere
scores MAE = base-rate-of-zeros. So the table also carries `zero_frac` and two AUCs:

  auc_pooled   ranks every proposal in the split against every other. Inflated by between-scene
               variation the deployed argmax never uses.
  auc_within   mean AUC computed inside each scene, over the scenes that contain both classes.
               This is the one that matters: deployment ranks 64 proposals of ONE scene.

Reads the pkl `tools/run_diag_oracle.sh` writes -- no GPU, no re-simulation.

  python tools/analyze_scorer_calibration.py <path>/<ts>_proposal_scores.pkl
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Dict, List

import numpy as np

# Must match `_sub_scores` in run_pdm_score_multi_gpu.py and SUBSCORE_HEAD_ORDER in
# agent_lightning_module.py.
SUBSCORE_NAMES = (
    "no_at_fault_collisions",
    "drivable_area_compliance",
    "ego_progress",
    "time_to_collision_within_bound",
    "comfort",
    "driving_direction_compliance",
)
# The three the RL runs keep losing. Everything else is reported for context only.
SAFETY_NAMES = ("no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound")


def _auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Mann-Whitney AUC with mid-ranks, so exact ties count as half a win rather than a win."""
    positives = labels > 0.5
    num_pos, num_neg = int(positives.sum()), int((~positives).sum())
    if num_pos == 0 or num_neg == 0:
        return np.nan

    order = np.argsort(scores, kind="stable")
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_scores = scores[order]
    start = 0
    for stop in range(1, len(scores) + 1):
        if stop == len(scores) or sorted_scores[stop] != sorted_scores[start]:
            ranks[order[start:stop]] = 0.5 * (start + stop - 1) + 1.0
            start = stop
    return float((ranks[positives].sum() - num_pos * (num_pos + 1) / 2.0) / (num_pos * num_neg))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("pkl", type=Path)
    parser.add_argument("--auc-threshold", type=float, default=0.85,
                        help="the pre-registered bar, on the three safety metrics' within-scene AUC: "
                             "above this the scorer already separates safe from unsafe proposals and "
                             "perception supervision is not the binding constraint")
    args = parser.parse_args()

    with open(args.pkl, "rb") as handle:
        data: Dict[str, Dict[str, np.ndarray]] = pickle.load(handle)

    missing = [token for token, record in data.items() if "pred_subprobs" not in record]
    if missing:
        raise KeyError(
            f"{len(missing)}/{len(data)} tokens have no `pred_subprobs`. This pkl predates the dump; "
            "re-run tools/run_diag_oracle.sh."
        )

    true_all = np.concatenate([r["true_subscores"].astype(np.float64) for r in data.values()])
    pred_all = np.concatenate([r["pred_subprobs"].astype(np.float64) for r in data.values()])
    per_scene = [
        (r["true_subscores"].astype(np.float64), r["pred_subprobs"].astype(np.float64))
        for r in data.values()
    ]
    print(f"{len(data)} tokens x {true_all.shape[0] // len(data)} proposals = {true_all.shape[0]} rows\n")

    header = f"{'metric':<38}{'true':>7}{'pred':>7}{'zero%':>7}{'MAE':>8}{'pooled':>8}{'within':>8}"
    print(header)
    print("-" * len(header))

    verdict: Dict[str, float] = {}
    for index, name in enumerate(SUBSCORE_NAMES):
        true_col, pred_col = true_all[:, index], pred_all[:, index]
        # 0.5 is the "at fault but no collision" middle class for noc / ddc; the training target
        # folds it to 0, so score it the way it was fitted.
        binary_true = np.where(true_col == 0.5, 0.0, true_col)
        mae = float(np.abs(pred_col - binary_true).mean())

        within: List[float] = []
        for scene_true, scene_pred in per_scene:
            scene_binary = np.where(scene_true[:, index] == 0.5, 0.0, scene_true[:, index])
            if name == "ego_progress":
                continue
            value = _auc(scene_binary, scene_pred[:, index])
            if not np.isnan(value):
                within.append(value)

        pooled = np.nan if name == "ego_progress" else _auc(binary_true, pred_col)
        within_mean = float(np.mean(within)) if within else np.nan
        verdict[name] = within_mean
        print(
            f"{name:<38}{binary_true.mean():>7.3f}{pred_col.mean():>7.3f}"
            f"{100.0 * (binary_true < 0.5).mean():>7.2f}{mae:>8.4f}"
            f"{pooled:>8.4f}{within_mean:>8.4f}"
            + (f"  ({len(within)} scenes)" if within else "")
        )

    # AUC, not MAE, is the bar: these labels are ~95% positive, so a head that emits the column mean
    # everywhere scores MAE 0.038 on noc while separating nothing (verified against a constant
    # control). AUC is invariant to that.
    worst = min(verdict[name] for name in SAFETY_NAMES)
    worst_name = min(SAFETY_NAMES, key=lambda name: verdict[name])
    print(
        f"\nworst safety within-scene AUC = {worst:.4f} ({worst_name}) vs threshold "
        f"{args.auc_threshold:g} -> "
        + (
            "scorer already separates safe from unsafe proposals of the same scene; perception "
            "supervision is not the binding constraint, and its only remaining route is changing "
            "what the generator proposes"
            if worst >= args.auc_threshold
            else "scorer cannot rank safety within a scene; perception supervision has something to fix"
        )
    )
    print(
        "Read `within` before acting on MAE: a within-scene AUC near 0.5 means the head cannot "
        "separate safe from unsafe proposals of the same scene no matter how small its MAE is."
    )
    print(
        "`zero%` is the base rate. MAE is bounded below by it for a constant predictor, which is "
        "why it is context and not the verdict."
    )


if __name__ == "__main__":
    main()
