# ------------------------------------------------------------------------
# Copyright (c) 2026 AFARI-Model. All Rights Reserved.
# ------------------------------------------------------------------------
"""Compares PDMScorerTorch against the shapely PDMScorer on a synthetic scene.

The golden check needs a metric cache, which only exists on the training pod. This builds an
equivalent scene from scratch -- real shapely polygons, real nuPlan tracked objects -- so the port
can be validated anywhere. Proposals are deliberately hostile: lateral offsets that leave the
drivable area, headings that put agents ahead and behind, and zero-speed proposals, because a
well-behaved trajectory never reaches the collision or off-road branches at all.

Usage: python tools/test_pdm_score_torch_synthetic.py [--seed 0] [--scenes 8] [--proposals 16]
"""

from __future__ import annotations

import argparse
import sys
from types import SimpleNamespace

import numpy as np
import torch
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D
from nuplan.common.actor_state.static_object import StaticObject
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from shapely.geometry import LineString, Polygon

from navsim.agents.chainflow_vla.utils.pdm_score import PDMScorer, PDMScorerConfig
from navsim.agents.chainflow_vla.utils.pdm_score_bundle import build_score_bundle
from navsim.agents.chainflow_vla.utils.pdm_score_torch import PDMScorerTorch
from navsim.agents.chainflow_vla.utils.pdm_score_torch import _ego_coords as torch_ego_coords
from navsim.planning.simulation.planner.pdm_planner.observation.pdm_occupancy_map import (
    PDMDrivableMap,
    PDMOccupancyMap,
)
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import (
    MultiMetricIndex,
    StateIndex,
    WeightedMetricIndex,
)

N_POSES = 40
N_OBS = 51


class FakeObservation:
    """The subset of PDMObservation that PDMScorer and build_score_bundle actually read."""

    def __init__(self, occupancy_maps, unique_objects):
        self._occupancy_maps = occupancy_maps
        self.unique_objects = unique_objects
        self.red_light_token = "red_light"
        self.collided_track_ids = []
        self._global_to_local_idcs = list(range(len(occupancy_maps)))

    def __getitem__(self, time_idx):
        return self._occupancy_maps[time_idx]


def _oriented_box_corners(x, y, heading, half_length, half_width):
    cos, sin = np.cos(heading), np.sin(heading)
    offsets = np.array(
        [
            [half_length, half_width],
            [-half_length, half_width],
            [-half_length, -half_width],
            [half_length, -half_width],
        ]
    )
    rotation = np.array([[cos, sin], [-sin, cos]])
    return np.array([x, y]) + offsets @ rotation


def _build_map(rng):
    """A few lanes, a roadblock, an intersection and a carpark, all concave-capable quads."""
    tokens, map_types, geometries = [], [], []

    for lane_idx in range(6):
        y0 = -6.0 + lane_idx * 4.0
        # Deliberately non-rectangular so the crossing-number path sees slanted edges.
        ring = np.array(
            [
                [-20.0, y0],
                [60.0, y0 + rng.uniform(-1.0, 1.0)],
                [60.0, y0 + 4.0 + rng.uniform(-1.0, 1.0)],
                [-20.0, y0 + 4.0],
            ]
        )
        tokens.append(f"lane_{lane_idx}")
        map_types.append(SemanticMapLayer.LANE if lane_idx % 2 == 0 else SemanticMapLayer.LANE_CONNECTOR)
        geometries.append(Polygon(ring.astype(np.float32)))

    tokens.append("roadblock_0")
    map_types.append(SemanticMapLayer.ROADBLOCK)
    geometries.append(Polygon(np.array([[-20.0, -6.0], [60.0, -6.0], [60.0, 18.0], [-20.0, 18.0]], dtype=np.float32)))

    tokens.append("intersection_0")
    map_types.append(SemanticMapLayer.INTERSECTION)
    geometries.append(Polygon(np.array([[10.0, -6.0], [30.0, -6.0], [30.0, 18.0], [10.0, 18.0]], dtype=np.float32)))

    tokens.append("carpark_0")
    map_types.append(SemanticMapLayer.CARPARK_AREA)
    # An L, so at least one polygon is genuinely concave.
    geometries.append(
        Polygon(
            np.array(
                [[35.0, 18.0], [55.0, 18.0], [55.0, 30.0], [45.0, 30.0], [45.0, 24.0], [35.0, 24.0]],
                dtype=np.float32,
            )
        )
    )

    route_lane_ids = ["lane_2", "lane_3"]
    return PDMDrivableMap(tokens, map_types, np.asarray(geometries, dtype=object)), route_lane_ids


def _build_observation(rng):
    """Agents that enter and leave, some stopped, some static objects, boxes as 4-corner rings."""
    n_agents = 9
    starts = rng.uniform([-5.0, -4.0], [40.0, 16.0], size=(n_agents, 2))
    headings = rng.uniform(-np.pi, np.pi, size=n_agents)
    speeds = np.where(rng.random(n_agents) < 0.4, 0.0, rng.uniform(1.0, 8.0, size=n_agents))
    sizes = rng.uniform([2.0, 1.0], [5.0, 2.2], size=(n_agents, 2))
    # Two windows per agent so tokens appear and disappear across the horizon.
    first_seen = rng.integers(0, 6, size=n_agents)
    last_seen = rng.integers(N_OBS - 8, N_OBS, size=n_agents)
    is_static = rng.random(n_agents) < 0.25

    unique_objects = {}
    for agent_idx in range(n_agents):
        token = f"agent_{agent_idx}"
        box = OrientedBox(
            StateSE2(starts[agent_idx, 0], starts[agent_idx, 1], headings[agent_idx]),
            length=sizes[agent_idx, 0],
            width=sizes[agent_idx, 1],
            height=1.8,
        )
        metadata = SceneObjectMetadata(timestamp_us=0, token=token, track_id=agent_idx, track_token=token)
        if is_static[agent_idx]:
            unique_objects[token] = StaticObject(TrackedObjectType.GENERIC_OBJECT, box, metadata)
        else:
            unique_objects[token] = Agent(
                TrackedObjectType.VEHICLE,
                box,
                StateVector2D(speeds[agent_idx] * np.cos(headings[agent_idx]), speeds[agent_idx] * np.sin(headings[agent_idx])),
                metadata,
            )

    occupancy_maps = []
    for time_idx in range(N_OBS):
        tokens, geometries = [], []
        for agent_idx in range(n_agents):
            if not (first_seen[agent_idx] <= time_idx <= last_seen[agent_idx]):
                continue
            travelled = speeds[agent_idx] * time_idx * 0.1
            x = starts[agent_idx, 0] + travelled * np.cos(headings[agent_idx])
            y = starts[agent_idx, 1] + travelled * np.sin(headings[agent_idx])
            corners = _oriented_box_corners(
                x, y, headings[agent_idx], sizes[agent_idx, 0] / 2.0, sizes[agent_idx, 1] / 2.0
            )
            tokens.append(f"agent_{agent_idx}")
            geometries.append(Polygon(corners))
        occupancy_maps.append(PDMOccupancyMap(tokens, np.asarray(geometries, dtype=object)))

    return FakeObservation(occupancy_maps, unique_objects)


def _build_states(rng, n_proposals):
    """Proposal state arrays with lateral spread and zero-speed rows."""
    n_time = N_POSES + 1
    states = np.zeros((n_proposals, n_time, StateIndex.size()), dtype=np.float64)
    for proposal_idx in range(n_proposals):
        stopped = proposal_idx % 5 == 0
        # Every third proposal is jittery, otherwise the comfort bounds are never violated.
        jittery = proposal_idx % 3 == 1
        speed = 0.0 if stopped else rng.uniform(1.0, 12.0)
        curvature = rng.uniform(-0.06, 0.06)
        lateral = rng.uniform(-8.0, 8.0)
        heading = np.cumsum(np.full(n_time, curvature * 0.1))
        if jittery:
            heading = heading + 0.35 * np.sin(np.arange(n_time) * 1.7)
        x = np.cumsum(speed * 0.1 * np.cos(heading))
        y = lateral + np.cumsum(speed * 0.1 * np.sin(heading))
        states[proposal_idx, :, StateIndex.X] = x
        states[proposal_idx, :, StateIndex.Y] = y
        states[proposal_idx, :, StateIndex.HEADING] = heading
        states[proposal_idx, :, StateIndex.VELOCITY_X] = speed * np.cos(heading)
        states[proposal_idx, :, StateIndex.VELOCITY_Y] = speed * np.sin(heading)
        states[proposal_idx, :, StateIndex.ANGULAR_VELOCITY] = curvature * speed
    return states


def _reference(scorer, states, observation, centerline, route_lane_ids, drivable_area_map, pdm_progress, rear_axle):
    """PDMScorer plus the key-agent assembly that get_sub_score does inline."""
    final_scores = scorer.score_proposals(
        states, observation, centerline, route_lane_ids, drivable_area_map, pdm_progress
    )
    n_proposals = len(final_scores)
    key_agent_corners = np.zeros([n_proposals, N_POSES, 2, 4, 2])
    key_agent_labels = np.zeros([n_proposals, N_POSES, 2], dtype=bool)

    for proposal_idx in range(n_proposals):
        for column, track_ids, time_limits in (
            (0, scorer.proposal_fault_collided_track_ids, scorer._collision_time_idcs),
            (1, scorer.ttc_collided_track_ids, scorer._ttc_time_idcs),
        ):
            tokens = track_ids[proposal_idx]
            if not len(tokens):
                continue
            token = tokens[0]
            for time_idx in range(1, int(time_limits[proposal_idx]) + 1):
                if token in observation[time_idx].tokens:
                    key_agent_labels[proposal_idx][time_idx - 1, column] = True
                    key_agent_corners[proposal_idx][time_idx - 1, column] = np.array(
                        observation[time_idx][token].boundary.xy
                    ).T[:4]

    cos, sin = np.cos(rear_axle.heading), np.sin(rear_axle.heading)
    key_agent_corners[..., 0] -= rear_axle.x
    key_agent_corners[..., 1] -= rear_axle.y
    key_agent_corners = key_agent_corners.dot(np.array([[cos, -sin], [sin, cos]]))

    scores = np.stack(
        [
            scorer._multi_metrics[MultiMetricIndex.NO_COLLISION],
            scorer._multi_metrics[MultiMetricIndex.DRIVABLE_AREA],
            scorer._weighted_metrics[WeightedMetricIndex.PROGRESS],
            scorer._weighted_metrics[WeightedMetricIndex.TTC],
            scorer._weighted_metrics[WeightedMetricIndex.COMFORTABLE],
            scorer._weighted_metrics[WeightedMetricIndex.DRIVING_DIRECTION],
            final_scores,
        ],
        axis=-1,
    )
    return {
        "scores": scores,
        "key_agent_corners": key_agent_corners,
        "key_agent_labels": key_agent_labels,
        "ego_areas": scorer._ego_areas[:, 1:, 1:],
        "ego_areas_full": scorer._ego_areas.copy(),
        "ego_coords": scorer._ego_coords.copy(),
    }


def _wiring(seed: int, n_proposals: int) -> int:
    """End-to-end check of the training path: a fake lzma cache through both backends.

    The synthetic scorer test above feeds ``PDMScorerTorch`` state arrays directly, so it proves the
    math and nothing about the plumbing -- ``get_score_inputs``, the arrays/tensor split, and the
    stacking in ``compute_score`` are all untested by it. This pickles a cache to /tmp and runs
    ``get_sub_score`` against ``get_score_inputs`` + ``score_tensors``, which is exactly what
    ``CHAINFLOW_SCORE_BACKEND=torch_cpu`` does minus Ray.
    """
    import lzma
    import pickle
    import tempfile

    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.state_representation import TimePoint
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters

    from navsim.agents.chainflow_vla.utils import pdm_score as pdm_score_numpy
    from navsim.agents.chainflow_vla.utils.pdm_score import get_score_inputs, proposal_sampling
    from navsim.agents.chainflow_vla.utils.pdm_score_bundle import ScoreBundle
    from tools.check_score_equivalence import make_proposals

    rng = np.random.default_rng(seed)
    drivable_area_map, route_lane_ids = _build_map(rng)
    metric_cache = SimpleNamespace(
        observation=_build_observation(rng),
        drivable_area_map=drivable_area_map,
        route_lane_ids=route_lane_ids,
        centerline=LineString(np.stack([np.linspace(-10.0, 55.0, 40), np.full(40, 2.0)], axis=-1)),
        pdm_progress=np.array([rng.uniform(0.0, 30.0)]),
        ego_state=EgoState.build_from_rear_axle(
            StateSE2(0.0, 0.0, 0.0),
            StateVector2D(6.0, 0.0),
            StateVector2D(0.0, 0.0),
            tire_steering_angle=0.0,
            time_point=TimePoint(0),
            vehicle_parameters=get_pacifica_parameters(),
        ),
    )
    poses = make_proposals(np.random.default_rng(seed), n_proposals)

    with tempfile.TemporaryDirectory() as directory:
        path = f"{directory}/wiring.xz"
        with lzma.open(path, "wb", preset=0) as handle:
            pickle.dump(metric_cache, handle)

        expected = pdm_score_numpy.get_sub_score(path, poses, False)
        (states, arrays, host), = get_score_inputs([{"token": path, "poses": poses, "test": False}])

    torch_scorer = PDMScorerTorch(proposal_sampling)
    actual = torch_scorer.score_tensors(states, ScoreBundle.from_arrays(arrays), host)

    names = ("scores", "key_agent_corners", "key_agent_labels", "ego_areas")
    ok = True
    for name, reference in zip(names, expected):
        produced = actual[name].numpy()
        if produced.shape != reference.shape or produced.dtype != reference.dtype:
            print(f"{name}: shape/dtype {produced.shape}/{produced.dtype} != "
                  f"{reference.shape}/{reference.dtype}")
            ok = False
            continue
        if reference.dtype == bool:
            mismatch = int((produced != reference).sum())
            print(f"{name}: {mismatch} mismatches")
            ok = ok and mismatch == 0
        else:
            delta = float(np.abs(produced - reference).max())
            print(f"{name}: max|delta| {delta:.3e}")
            ok = ok and delta == 0.0

    print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scenes", type=int, default=8)
    parser.add_argument("--proposals", type=int, default=16)
    parser.add_argument("--wiring", action="store_true",
                        help="run get_score_inputs + score_tensors against get_sub_score instead")
    args = parser.parse_args()

    if args.wiring:
        return _wiring(args.seed, args.proposals)

    proposal_sampling = TrajectorySampling(num_poses=N_POSES, interval_length=0.1)
    config = PDMScorerConfig()
    scorer = PDMScorer(proposal_sampling, config)
    torch_scorer = PDMScorerTorch(proposal_sampling, config)

    worst = {"scores": 0.0, "key_agent_corners": 0.0, "ego_coords": 0.0}
    flips = {name: 0 for name in ("collision", "drivable", "progress", "ttc", "comfort", "direction", "final")}
    # An all-passing scene proves nothing, so count how often each branch was actually reached.
    coverage = {
        "at_fault_collision": 0,
        "collision_score_half": 0,
        "off_road": 0,
        "ttc_infraction": 0,
        "direction_violation": 0,
        "uncomfortable": 0,
        "zero_progress": 0,
        "multiple_lanes_steps": 0,
        "nondrivable_steps": 0,
        "oncoming_steps": 0,
        "key_agent_rows": 0,
        "ttc_fallback": 0,
    }
    label_mismatch = area_mismatch = 0
    total_proposals = 0

    for scene_idx in range(args.scenes):
        rng = np.random.default_rng(args.seed + scene_idx)
        drivable_area_map, route_lane_ids = _build_map(rng)
        observation = _build_observation(rng)
        centerline = LineString(np.stack([np.linspace(-10.0, 55.0, 40), np.full(40, 2.0)], axis=-1))
        states = _build_states(rng, args.proposals)
        pdm_progress = np.array([rng.uniform(0.0, 30.0)])
        rear_axle = SimpleNamespace(x=0.0, y=0.0, heading=0.0)

        expected = _reference(
            scorer,
            states.copy(),
            observation,
            centerline,
            route_lane_ids,
            drivable_area_map,
            pdm_progress,
            rear_axle,
        )

        metric_cache = SimpleNamespace(
            observation=observation,
            drivable_area_map=drivable_area_map,
            route_lane_ids=route_lane_ids,
            centerline=centerline,
            pdm_progress=pdm_progress,
            ego_state=SimpleNamespace(rear_axle=rear_axle),
        )
        bundle = build_score_bundle(metric_cache)
        actual = torch_scorer.score(states.copy(), bundle, centerline)

        for name in ("scores", "key_agent_corners"):
            worst[name] = max(worst[name], float(np.abs(actual[name] - expected[name]).max()))
        # The corner coordinates are where torch and numpy can legitimately disagree (cos/sin differ
        # by 1 ulp), so report that gap explicitly rather than only its downstream effect.
        torch_coords = torch_ego_coords(
            torch.as_tensor(states, dtype=torch.float64),
            torch_scorer._vehicle_parameters.half_length,
            torch_scorer._vehicle_parameters.half_width,
            torch_scorer._vehicle_parameters.rear_axle_to_center,
        ).numpy()
        worst["ego_coords"] = max(
            worst["ego_coords"], float(np.abs(torch_coords - expected["ego_coords"]).max())
        )
        label_mismatch += int((actual["key_agent_labels"] != expected["key_agent_labels"]).sum())
        area_mismatch += int((actual["ego_areas"] != expected["ego_areas"]).sum())
        for column, name in enumerate(flips):
            flips[name] += int((actual["scores"][:, column] != expected["scores"][:, column]).sum())
        total_proposals += args.proposals

        reference_scores = expected["scores"]
        coverage["at_fault_collision"] += int((reference_scores[:, 0] < 1.0).sum())
        coverage["collision_score_half"] += int((reference_scores[:, 0] == 0.5).sum())
        coverage["off_road"] += int((reference_scores[:, 1] == 0.0).sum())
        coverage["ttc_infraction"] += int((reference_scores[:, 3] == 0.0).sum())
        coverage["direction_violation"] += int((reference_scores[:, 5] < 1.0).sum())
        coverage["uncomfortable"] += int((reference_scores[:, 4] == 0.0).sum())
        coverage["zero_progress"] += int((reference_scores[:, 2] == 0.0).sum())
        coverage["multiple_lanes_steps"] += int(expected["ego_areas_full"][..., 0].any(axis=-1).sum())
        coverage["nondrivable_steps"] += int(expected["ego_areas_full"][..., 1].any(axis=-1).sum())
        coverage["oncoming_steps"] += int(expected["ego_areas_full"][..., 2].any(axis=-1).sum())
        coverage["key_agent_rows"] += int(expected["key_agent_labels"].sum())
        coverage["ttc_fallback"] += int((reference_scores[:, 3] == 2.0).sum())

        print(
            f"scene {scene_idx}: max|d scores| {worst['scores']:.3e} "
            f"max|d corners| {worst['key_agent_corners']:.3e} "
            f"label mismatch {label_mismatch} ego_area mismatch {area_mismatch}"
        )

    print(f"\n{total_proposals} proposals over {args.scenes} scenes")
    print(f"max|delta scores|            {worst['scores']:.6e}")
    print(f"max|delta key_agent_corners| {worst['key_agent_corners']:.6e}")
    print(f"max|delta ego_coords|        {worst['ego_coords']:.6e}")
    print(f"key_agent_labels mismatches  {label_mismatch}")
    print(f"ego_areas mismatches         {area_mismatch}")
    for name, count in flips.items():
        print(f"  {name:<10} exact-mismatch {count}/{total_proposals}")

    print("\nbranch coverage (from the shapely reference):")
    for name, count in coverage.items():
        print(f"  {name:<22} {count}")
    uncovered = [name for name, count in coverage.items() if count == 0 and name != "ttc_fallback"]

    ok = (
        label_mismatch == 0
        and area_mismatch == 0
        and worst["scores"] < 1e-9
        and worst["key_agent_corners"] < 1e-9
    )
    if uncovered:
        print(f"\nWARNING: branches never reached, this run does not test them: {uncovered}")
    print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
