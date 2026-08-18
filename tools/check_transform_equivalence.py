# ------------------------------------------------------------------------
# Copyright (c) 2026 AFARI-Model. All Rights Reserved.
# ------------------------------------------------------------------------
"""Asserts the batched transform is bit-identical to the per-proposal EgoState loop it replaced.

The golden score check only sees the final scores, and columns 3..10 of trajectory_states are never
read downstream (BatchLQRTracker reads X/Y/HEADING only), so a bug there would be invisible to it.
This compares the whole (n_proposals, 41, 11) array against the original code path instead.

Reports max |delta| per column and, for X/Y/HEADING, the number of differing elements. Anything
non-zero has to be explained rather than tolerated -- the rear-axle -> center -> rear-axle round trip
inside CarFootprint and scipy's interp1d slope form are both reproduced deliberately.

    python tools/check_transform_equivalence.py --samples 8
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np

from navsim.common.dataclasses import Trajectory
from navsim.evaluate.pdm_score import (
    get_trajectory_as_array,
    transform_trajectories_as_array,
    transform_trajectory,
)
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import StateIndex

COLUMN_NAMES = (
    "X",
    "Y",
    "HEADING",
    "VELOCITY_X",
    "VELOCITY_Y",
    "ACCELERATION_X",
    "ACCELERATION_Y",
    "STEERING_ANGLE",
    "STEERING_RATE",
    "ANGULAR_VELOCITY",
    "ANGULAR_ACCELERATION",
)


def make_proposals(rng, n_proposals: int, n_poses: int = 8) -> np.ndarray:
    """Same generator as tools/check_score_equivalence.py -- half benign, half hostile."""
    benign = n_proposals // 2
    poses = np.zeros((n_proposals, n_poses, 3), dtype=np.float32)
    poses[:benign, :, 0] = np.cumsum(rng.uniform(0.0, 6.0, (benign, n_poses)), axis=-1)
    poses[:benign, :, 1] = np.cumsum(rng.uniform(-1.5, 1.5, (benign, n_poses)), axis=-1)
    poses[:benign, :, 2] = rng.uniform(-0.3, 0.3, (benign, n_poses))

    hostile = n_proposals - benign
    speed = rng.uniform(-1.0, 12.0, (hostile, 1))
    lateral = rng.uniform(-8.0, 8.0, (hostile, 1))
    ramp = np.linspace(0.0, 1.0, n_poses)[None, :]
    poses[benign:, :, 0] = speed * ramp * n_poses * 0.1 * 10.0
    poses[benign:, :, 1] = lateral * ramp**2
    poses[benign:, :, 2] = rng.uniform(-0.8, 0.8, (hostile, 1)) * ramp
    return poses


def reference(poses: np.ndarray, initial_ego_state, proposal_sampling) -> np.ndarray:
    """The loop that get_sub_score used to run."""
    states = []
    for model_trajectory in poses:
        trajectory = transform_trajectory(Trajectory(model_trajectory), initial_ego_state)
        states.append(
            get_trajectory_as_array(trajectory, proposal_sampling, initial_ego_state.time_point)
        )
    return np.stack(states, axis=0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--proposals", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    import lzma
    import pickle

    from navsim.agents.chainflow_vla.utils.pdm_score import simulator
    from navsim.common.dataloader import MetricCacheLoader

    root = os.getenv("NAVSIM_METRIC_CACHE_ROOT")
    if root is None:
        raise RuntimeError("NAVSIM_METRIC_CACHE_ROOT must be set (source tools/env.sh)")
    paths = list(MetricCacheLoader(Path(root) / "ipad_metric_cache").metric_cache_paths.values())

    rng = np.random.default_rng(args.seed)
    stride = max(1, len(paths) // args.samples)

    max_delta = np.zeros(StateIndex.size())
    differing = np.zeros(StateIndex.size(), dtype=np.int64)
    elements = 0
    reference_time = batched_time = 0.0

    for path in paths[: args.samples * stride : stride]:
        with lzma.open(path, "rb") as handle:
            metric_cache = pickle.load(handle)
        initial_ego_state = metric_cache.ego_state
        poses = make_proposals(rng, args.proposals)

        clock = time.perf_counter()
        expected = reference(poses, initial_ego_state, simulator.proposal_sampling)
        reference_time += time.perf_counter() - clock

        clock = time.perf_counter()
        actual = transform_trajectories_as_array(
            poses,
            initial_ego_state,
            Trajectory(poses[0]).trajectory_sampling,
            simulator.proposal_sampling,
        )
        batched_time += time.perf_counter() - clock

        assert actual.shape == expected.shape, f"{actual.shape} != {expected.shape}"
        assert actual.dtype == expected.dtype, f"{actual.dtype} != {expected.dtype}"
        delta = np.abs(actual - expected)
        max_delta = np.maximum(max_delta, delta.reshape(-1, StateIndex.size()).max(axis=0))
        differing += (delta.reshape(-1, StateIndex.size()) != 0).sum(axis=0)
        elements += delta.size // StateIndex.size()

    print(f"{args.samples} samples x {args.proposals} proposals, {elements} rows per column")
    print(f"{'column':>22} {'max |delta|':>13} {'differing':>10}")
    for index, name in enumerate(COLUMN_NAMES):
        print(f"{name:>22} {max_delta[index]:>13.3e} {differing[index]:>10d}")

    print()
    print(f"reference {reference_time / args.samples * 1e3:.1f} ms/sample")
    print(f"batched   {batched_time / args.samples * 1e3:.1f} ms/sample")
    if max_delta.max() == 0.0:
        print("BIT-IDENTICAL")
        return 0
    print("MISMATCH")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
