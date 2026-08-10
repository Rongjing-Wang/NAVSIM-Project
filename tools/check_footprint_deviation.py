#!/usr/bin/env python
"""
Step 0b kill switch: does the *planned* footprint support NOC/TTC at all?

The analytic collision term computes geometry on the trajectory the model outputs. The simulator
scores the trajectory an LQR controller actually tracks. `get_sub_score`
(navsim/agents/chainflow_vla/utils/pdm_score.py:562) builds both:

    trajectory_states  = interpolated open-loop poses   (pdm_score.py:574-579)
    simulated_states   = simulator.simulate_proposals(...)  (pdm_score.py:581)

and scores only the latter. If the two diverge enough to flip NOC or TTC, then an analytic term on
the planned trajectory is measuring the wrong object and cannot *replace* the learned NOC head.

    python tools/check_footprint_deviation.py <proposal_scores.pkl> <metric_cache_dir> [max_tokens]

Proposals come from the `proposals` entry of the oracle pickle, so no model forward pass is needed.

Which scorer: this uses the *eval* PDMScorer
(navsim/planning/simulation/planner/pdm_planner/scoring/pdm_scorer.py), not the training fork in
chainflow_vla/utils/pdm_score.py. The two forks differ only in progress normalization; their NOC and
TTC logic is the same, and the eval scorer is the one whose output is the reported PDMS. It also
avoids the fork's `pdm_progress` argument, which only the navtrain ipad caches carry.

Gate: NOC flip rate > 2%, or a selected-score shift > 0.005, means the analytic footprint cannot
replace the NOC head -- fall back to feeding it in as an extra feature instead.
"""

import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

from navsim.common.dataclasses import Trajectory
from navsim.common.dataloader import MetricCacheLoader
from navsim.evaluate.pdm_score import get_trajectory_as_array, transform_trajectory
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer, PDMScorerConfig
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import (
    state_array_to_coords_array,
)
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import (
    MultiMetricIndex,
    StateIndex,
    WeightedMetricIndex,
)

PROPOSAL_SAMPLING = TrajectorySampling(num_poses=40, interval_length=0.1)


def _with_longitudinal_velocity(states: np.ndarray) -> np.ndarray:
    """`transform_trajectory` zeros velocity (navsim/evaluate/pdm_score.py:44-53) because the LQR
    and bicycle model never read it -- but the scorer does, so the open-loop states cannot be
    scored as they come out. TTC skips any pose under `stopped_speed_threshold`
    (pdm_scorer.py:470) and `get_collision_type` calls a stopped ego not-at-fault
    (pdm_scorer_utils.py:41), which returns NOC=TTC=1.0 for every proposal regardless of geometry.
    Recover speed by differencing the poses: the scorer only reads hypot(VELOCITY_X, VELOCITY_Y)
    projected along HEADING, so a longitudinal scalar is the faithful form.
    """
    filled = states.copy()
    xy = filled[..., StateIndex.POINT]
    speed = np.linalg.norm(np.gradient(xy, PROPOSAL_SAMPLING.interval_length, axis=-2), axis=-1)
    filled[..., StateIndex.VELOCITY_X] = speed
    filled[..., StateIndex.VELOCITY_Y] = 0.0
    return filled


def _score(scorer, states, metric_cache):
    """Run the scorer and pull out just the two geometry metrics."""
    scorer.score_proposals(
        states,
        metric_cache.observation,
        metric_cache.centerline,
        metric_cache.route_lane_ids,
        metric_cache.drivable_area_map,
    )
    return (
        scorer._multi_metrics[MultiMetricIndex.NO_COLLISION, :].copy(),
        scorer._weighted_metrics[WeightedMetricIndex.TTC, :].copy(),
    )


def _curvature(poses: np.ndarray) -> float:
    """Max |dheading| per metre travelled over the proposal, as a turn-severity bucket key."""
    xy = poses[:, :2]
    step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    dtheta = np.abs(np.diff(np.unwrap(poses[:, 2])))
    return float(np.max(dtheta / np.maximum(step, 1e-3)))


def main(pkl_path: Path, cache_dir: Path, max_tokens: int) -> int:
    with open(pkl_path, "rb") as f:
        details = pickle.load(f)

    if not any("proposals" in d for d in details.values()):
        print(
            "This pickle has no `proposals` entry -- it predates the `_proposals` dump in\n"
            "run_pdm_score_multi_gpu.py::_oracle_diagnostic_row. Re-run tools/run_eval_oracle.sh."
        )
        return 2

    loader = MetricCacheLoader(cache_dir)
    simulator = PDMSimulator(PROPOSAL_SAMPLING)
    scorer = PDMScorer(PROPOSAL_SAMPLING, PDMScorerConfig())

    tokens = [t for t in details if "proposals" in details[t]]
    tokens = [t for t in tokens if t in set(loader.tokens)]
    if not tokens:
        print(f"no overlap between {len(details)} pickle tokens and the caches in {cache_dir}")
        return 1
    tokens = tokens[:max_tokens]

    noc_cm = np.zeros((3, 3))  # NOC takes values {0.0, 0.5, 1.0}
    ttc_cm = np.zeros((2, 2))
    noc_levels = [0.0, 0.5, 1.0]
    corner_err = []
    err_by_t = defaultdict(list)
    worst_corner = (0.0, "", -1)  # (max L2, token, proposal idx) -- for chasing outliers
    flips_by_curv = defaultdict(lambda: [0, 0])
    sel_sim, sel_open = [], []
    n_pairs = 0
    n_failed = 0

    for i, token in enumerate(tokens):
        try:
            metric_cache = loader.get_from_token(token)
            detail = details[token]
            proposals = np.asarray(detail["proposals"], dtype=np.float64)
            logits = np.asarray(detail["proposal_logits"], dtype=np.float64)
            true_scores = np.asarray(detail["true_scores"], dtype=np.float64)

            initial_ego_state = metric_cache.ego_state
            trajectory_states = np.stack(
                [
                    get_trajectory_as_array(
                        transform_trajectory(Trajectory(p), initial_ego_state),
                        PROPOSAL_SAMPLING,
                        initial_ego_state.time_point,
                    )
                    for p in proposals
                ],
                axis=0,
            )
            simulated_states = simulator.simulate_proposals(trajectory_states, initial_ego_state)

            noc_sim, ttc_sim = _score(scorer, simulated_states, metric_cache)
            noc_open, ttc_open = _score(scorer, _with_longitudinal_velocity(trajectory_states), metric_cache)
        except Exception as exc:  # a bad cache should not abort a 300-token sweep
            n_failed += 1
            print(f"  [{i}] {token} failed: {type(exc).__name__}: {exc}")
            continue

        # Footprint deviation, per corner, per timestep. state_array_to_coords_array returns
        # BBCoordsIndex = 4 corners then CENTER; keep the corners only.
        sim_corners = state_array_to_coords_array(simulated_states, scorer._vehicle_parameters)[..., :4, :]
        open_corners = state_array_to_coords_array(trajectory_states, scorer._vehicle_parameters)[..., :4, :]
        err = np.linalg.norm(sim_corners - open_corners, axis=-1)  # [n_prop, 41, 4]
        corner_err.append(err.reshape(-1))
        if err.max() > worst_corner[0]:
            worst_corner = (float(err.max()), token, int(np.unravel_index(err.argmax(), err.shape)[0]))
        for t in range(err.shape[1]):
            err_by_t[t].append(err[:, t].mean())

        for a, b in zip(noc_sim, noc_open):
            # NOC is exactly 0.0 / 0.5 / 1.0; *2 indexes the bucket without float equality.
            noc_cm[int(round(float(a) * 2)), int(round(float(b) * 2))] += 1
        for a, b in zip(ttc_sim, ttc_open):
            ttc_cm[int(a >= 0.5), int(b >= 0.5)] += 1
        n_pairs += len(noc_sim)

        for p, a, b in zip(proposals, noc_sim, noc_open):
            bucket = "straight" if _curvature(p) < 0.02 else "turning"
            flips_by_curv[bucket][0] += int(a != b)
            flips_by_curv[bucket][1] += 1

        # What the disagreement costs the selector: veto on sim labels vs on open-loop labels.
        for noc, ttc, out in ((noc_sim, ttc_sim, sel_sim), (noc_open, ttc_open, sel_open)):
            clean = (noc >= 1.0) & (ttc >= 1.0)
            idx = int(np.flatnonzero(clean)[np.argmax(logits[clean])]) if clean.any() else int(np.argmax(logits))
            out.append(true_scores[idx])

    if not n_pairs:
        print("no tokens scored successfully")
        return 1

    all_err = np.concatenate(corner_err)
    noc_flip = (noc_cm.sum() - np.trace(noc_cm)) / noc_cm.sum()
    ttc_flip = (ttc_cm.sum() - np.trace(ttc_cm)) / ttc_cm.sum()
    shift = abs(float(np.mean(sel_sim)) - float(np.mean(sel_open)))

    print(f"tokens scored          : {len(tokens) - n_failed} (failed {n_failed}), {n_pairs} proposals")
    print()
    print("corner L2, simulated vs open-loop (metres)")
    print(f"  mean {all_err.mean():.3f}   p95 {np.percentile(all_err, 95):.3f}   max {all_err.max():.3f}")
    print(f"  max at token {worst_corner[1]}, proposal {worst_corner[2]}")
    worst_t = sorted(err_by_t, key=lambda t: -np.mean(err_by_t[t]))[:5]
    print("  worst timesteps: " + ", ".join(f"t={t} ({np.mean(err_by_t[t]):.3f}m)" for t in worst_t))
    print(f"  t<=5 (0.5s) mean {np.mean([np.mean(err_by_t[t]) for t in range(6)]):.3f}m"
          f"   t>=35 mean {np.mean([np.mean(err_by_t[t]) for t in range(35, 41)]):.3f}m")
    print()
    print(f"NOC flip rate : {noc_flip * 100:.2f}%   (rows = simulated, cols = open-loop; 0.0/0.5/1.0)")
    for r, lvl in enumerate(noc_levels):
        print(f"    sim={lvl:<4} " + " ".join(f"{int(v):7d}" for v in noc_cm[r]))
    print(f"TTC flip rate : {ttc_flip * 100:.2f}%")
    for r, lvl in enumerate([0.0, 1.0]):
        print(f"    sim={lvl:<4} " + " ".join(f"{int(v):7d}" for v in ttc_cm[r]))
    print()
    for bucket, (flips, total) in sorted(flips_by_curv.items()):
        print(f"NOC flips, {bucket:<9}: {flips}/{total} = {flips / max(total, 1) * 100:.2f}%")
    print()
    print(f"selected score, veto on simulated labels : {np.mean(sel_sim):.4f}")
    print(f"selected score, veto on open-loop labels : {np.mean(sel_open):.4f}")
    print(f"shift                                    : {shift:.4f}")
    print()
    ok = noc_flip <= 0.02 and shift <= 0.005
    print(f"verdict: {'PROCEED' if ok else 'STOP'}  (gates: NOC flip <= 2%, shift <= 0.005)")
    if not ok:
        print("  the analytic footprint cannot replace the NOC head; re-scope it to an extra input feature.")
    return 0


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        print(__doc__)
        raise SystemExit(2)
    raise SystemExit(main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) == 4 else 300))
