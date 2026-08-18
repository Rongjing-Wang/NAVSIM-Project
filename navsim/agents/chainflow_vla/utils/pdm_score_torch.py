# ------------------------------------------------------------------------
# Copyright (c) 2026 AFARI-Model. All Rights Reserved.
# ------------------------------------------------------------------------
"""Torch port of the fork's PDMScorer geometry, so scoring runs where the GPU is otherwise idle.

Mirrors ``pdm_score.PDMScorer`` method for method. Only the geometry moves: point-in-polygon,
box/box and segment/box intersection, and the two collided-token state machines. ``_calculate_progress``
stays on shapely and ``_calculate_is_comfortable`` stays on scipy, because both are cheap once
batched (~12 ms and ~5 ms of the original 268 ms) and both are bit-exact there -- there is no reason
to spend equivalence risk on them.

torch and numpy disagree by ~1 ulp on cos/sin, so the ego corner coordinates this builds differ from
``PDMScorer._ego_coords`` by up to 7.1e-15 m, and every threshold comparison downstream therefore
carries a nonzero flip probability. That probability is small enough not to have been observed:
``tools/test_pdm_score_torch_synthetic.py --scenes 30 --proposals 32`` gets max|delta| == 0 on all
seven score columns, ``key_agent_corners``, ``key_agent_labels`` and ``ego_areas`` over 960
proposals, with every branch demonstrably reached. Treat that as a measured flip rate of 0/960, not
as a proof -- rerun the golden check (tools/check_score_equivalence.py --backend torch_cpu) rather
than assuming.

Which token lands in ``proposal_fault_collided_track_ids[0]`` depends on shapely's STRtree traversal
order. That order is the tree's leaf order and does not depend on the query geometry, so
``ScoreBundle.agent_tree_rank`` carries it over and the choice is reproduced rather than approximated.
"""

from __future__ import annotations

import os
from typing import Dict, Optional

import numpy as np
import shapely
from shapely import creation

from navsim.agents.chainflow_vla.utils.pdm_score_bundle import ScoreBundle
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import ego_is_comfortable
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import (
    BBCoordsIndex,
    EgoAreaIndex,
    MultiMetricIndex,
    StateIndex,
    WeightedMetricIndex,
)

import torch

# get_collision_type's own default, which the call site never overrode. Deliberately not
# config.stopped_speed_threshold (5e-03) -- the two are free to differ and do.
COLLISION_EGO_STOPPED_SPEED = 5e-02
AHEAD_ANGLE = float(np.deg2rad(30))
BEHIND_ANGLE = float(np.deg2rad(150))
FUTURE_TIME_IDCS = (0, 3, 6, 9)

# The two thresholds an arccos is compared against, so "should be fine" can be replaced by a number.
# Enabled by CHAINFLOW_SCORE_PHASE_TIMING like the other diagnostics.
TIE_COUNTS: Dict[str, int] = {
    "collision_angle_near_threshold": 0,
    "ttc_angle_near_threshold": 0,
    "samples": 0,
}
_NEAR_THRESHOLD = 1e-9

# Packs (visit order, STRtree leaf rank) into one sortable float64 key. Must exceed the agent count.
_KEY_STRIDE = 4096


def _counting_enabled() -> bool:
    return bool(os.getenv("CHAINFLOW_SCORE_PHASE_TIMING"))


def _quad_normals(quad: torch.Tensor) -> torch.Tensor:
    """Outward edge normals of a convex polygon, shape ``(..., n_corners, 2)``."""
    edges = torch.roll(quad, -1, dims=-2) - quad
    return torch.stack([-edges[..., 1], edges[..., 0]], dim=-1)


def _projection_gap(a: torch.Tensor, b: torch.Tensor, axes: torch.Tensor) -> torch.Tensor:
    """Widest separation between two convex point sets along each of ``axes``.

    ``a``, ``b`` and ``axes`` broadcast independently, which is the whole point: the ego box carries
    an agent axis of length 1 and the agent boxes a proposal axis of length 1, so concatenating both
    normal sets into one tensor would force a materialization of the full product.
    """
    axes_t = axes.transpose(-1, -2)
    projection_a = torch.matmul(a, axes_t)
    projection_b = torch.matmul(b, axes_t)
    return torch.maximum(
        projection_a.amin(-2) - projection_b.amax(-2),
        projection_b.amin(-2) - projection_a.amax(-2),
    )


def _boxes_intersect(ego: torch.Tensor, agents: torch.Tensor) -> torch.Tensor:
    """``(..., 4, 2)`` against ``(..., 4, 2)``, broadcasting the leading dims.

    ``shapely.intersects`` counts touching as intersecting, so the predicate is ``gap <= 0`` on every
    axis rather than ``< 0``.
    """
    return ~(
        (_projection_gap(ego, agents, _quad_normals(ego)) > 0).any(-1)
        | (_projection_gap(ego, agents, _quad_normals(agents)) > 0).any(-1)
    )


def _segment_intersects_box(segment: torch.Tensor, agents: torch.Tensor) -> torch.Tensor:
    """``(..., 2, 2)`` segment against a ``(..., 4, 2)`` convex box."""
    direction = segment[..., 1, :] - segment[..., 0, :]
    perpendicular = torch.stack([-direction[..., 1], direction[..., 0]], dim=-1)
    segment_axes = torch.stack([direction, perpendicular], dim=-2)
    return ~(
        (_projection_gap(segment, agents, segment_axes) > 0).any(-1)
        | (_projection_gap(segment, agents, _quad_normals(agents)) > 0).any(-1)
    )


def _points_in_polygons(
    points: torch.Tensor,
    bundle: ScoreBundle,
    element_budget: int = 8_000_000,
) -> torch.Tensor:
    """Crossing-number point-in-polygon against every drivable polygon, shape ``(n_points, n_polygons)``.

    The half-open ``(y1 > py) != (y2 > py)`` rule is what makes this consistent on the edges that
    adjacent lane polygons share; GEOS reaches the same answer for any point not exactly on an edge.

    An AABB prefilter decides which polygons a point is tested against at all. Without it this is
    ``n_points x n_edges`` -- 13120 x 18822 = 247M float64 edge tests per sample, which is why the
    first CUDA port was 68 ms per sample and lost to shapely fanned out over Ray workers. The
    surviving fraction was measured on real caches at 2.35%, worst case 4.53%
    (exp/bench_points_in_polygons.log). A point inside a polygon always lies within the polygon's
    bounds and the comparison is inclusive on all four sides, so no true hit can be dropped, and the
    arithmetic on each surviving (point, edge) pair is unchanged -- the result is bit-identical, not
    approximate.
    """
    n_points = points.shape[0]
    n_polygons = bundle.n_polygons
    inside = torch.zeros((n_points, n_polygons), dtype=torch.bool, device=points.device)
    if bundle.edge_xy.shape[0] == 0 or n_polygons == 0:
        return inside

    aabb = bundle.polygon_aabb
    px, py = points[:, 0:1], points[:, 1:2]
    candidate = (
        (px >= aabb[:, 0]) & (py >= aabb[:, 1]) & (px <= aabb[:, 2]) & (py <= aabb[:, 3])
    )
    pair_point, pair_polygon = candidate.nonzero(as_tuple=True)
    n_pairs = pair_point.shape[0]
    if n_pairs == 0:
        return inside

    counts = bundle.polygon_edge_count[pair_polygon]
    starts = bundle.polygon_edge_start[pair_polygon]
    # One sync, to size the chunks. The dense version paid 31 chunk iterations instead.
    total = int(counts.sum())
    pairs_per_chunk = max(1, n_pairs * element_budget // max(1, total))

    for begin in range(0, n_pairs, pairs_per_chunk):
        end = min(begin + pairs_per_chunk, n_pairs)
        chunk_counts = counts[begin:end]
        # Expand each candidate pair into one entry per edge of its polygon.
        group = torch.repeat_interleave(
            torch.arange(end - begin, device=points.device), chunk_counts
        )
        within = torch.arange(group.shape[0], device=points.device) - (
            torch.cumsum(chunk_counts, 0) - chunk_counts
        )[group]
        x1, y1, x2, y2 = bundle.edge_xy[starts[begin:end][group] + within].unbind(-1)

        chunk_points = points[pair_point[begin:end][group]]
        qx, qy = chunk_points[:, 0], chunk_points[:, 1]
        straddles = (y1 > qy) != (y2 > qy)
        # Horizontal edges give 0/0 here, but they never straddle, so the mask discards them.
        x_intersection = (x2 - x1) * (qy - y1) / (y2 - y1) + x1
        crossings = straddles & (qx < x_intersection)

        parity = torch.zeros(end - begin, dtype=torch.int32, device=points.device)
        parity.index_add_(0, group, crossings.to(torch.int32))
        inside[pair_point[begin:end], pair_polygon[begin:end]] = (parity & 1).to(torch.bool)

    return inside


def _ego_coords(states: torch.Tensor, half_length: float, half_width: float, rear_axle_to_center: float):
    """Bounding-box corners and center, mirroring ``state_array_to_coords_array``.

    Uses ``cos(heading + pi/2)`` rather than ``-sin(heading)`` so the arithmetic matches
    ``translate_lon_and_lat`` term for term.
    """
    headings = states[..., StateIndex.HEADING]
    cos, sin = torch.cos(headings), torch.sin(headings)
    centers = states[..., StateIndex.POINT] + torch.stack(
        [rear_axle_to_center * cos, rear_axle_to_center * sin], dim=-1
    )

    half_pi = float(np.pi / 2.0)
    cos_lat, sin_lat = torch.cos(headings + half_pi), torch.sin(headings + half_pi)

    def translate(lon: float, lat: float) -> torch.Tensor:
        return centers + torch.stack([lat * cos_lat + lon * cos, lat * sin_lat + lon * sin], dim=-1)

    coords = torch.empty(states.shape[:-1] + (len(BBCoordsIndex), 2), dtype=states.dtype, device=states.device)
    coords[..., BBCoordsIndex.CENTER, :] = centers
    coords[..., BBCoordsIndex.FRONT_LEFT, :] = translate(half_length, half_width)
    coords[..., BBCoordsIndex.FRONT_RIGHT, :] = translate(half_length, -half_width)
    coords[..., BBCoordsIndex.REAR_LEFT, :] = translate(-half_length, half_width)
    coords[..., BBCoordsIndex.REAR_RIGHT, :] = translate(-half_length, -half_width)
    return coords


def _relative_angle(centroids: torch.Tensor, ego_xy: torch.Tensor, heading: torch.Tensor) -> torch.Tensor:
    """Angle between ego heading and the direction to an agent centroid.

    Reads only the agent's position; ``get_agent_relative_angle``'s StateSE2 wrappers and the
    unique_objects heading lookup are dead code.
    """
    delta = centroids - ego_xy
    unit = delta / torch.linalg.norm(delta, dim=-1, keepdim=True)
    return torch.arccos(torch.cos(heading) * unit[..., 0] + torch.sin(heading) * unit[..., 1])


def _first_order_per_uid(
    order: torch.Tensor,
    uid: torch.Tensor,
    keep: torch.Tensor,
    n_proposals: int,
    n_uids: int,
    sentinel: float,
) -> torch.Tensor:
    """Earliest visit order at which each ``(proposal, token)`` pair satisfies ``keep``."""
    flat_uid = uid.reshape(n_proposals, -1)
    values = torch.where(keep, order, torch.full_like(order, sentinel)).reshape(n_proposals, -1)
    result = torch.full((n_proposals, n_uids), sentinel, dtype=values.dtype, device=values.device)
    return result.scatter_reduce_(1, flat_uid, values, reduce="amin")


def _first_recorded_uid(
    key: torch.Tensor,
    uid: torch.Tensor,
    recorded: torch.Tensor,
    n_proposals: int,
    sentinel: float,
) -> torch.Tensor:
    """Token of the first recorded pair per proposal, or -1 when none was recorded.

    ``proposal_fault_collided_track_ids[0]`` is the first pair appended in shapely's visit order, so
    ``key`` has to order by visit time first and STRtree leaf order second. That leaf order is what
    ``ScoreBundle.agent_tree_rank`` carries; with it the key is a bijection on recorded pairs, so
    there is no tie to break.
    """
    keys = torch.where(recorded, key, torch.full_like(key, sentinel)).reshape(n_proposals, -1)
    best, best_column = keys.min(dim=1)
    winner = uid.reshape(n_proposals, -1).gather(1, best_column[:, None]).squeeze(1)
    return torch.where(best < sentinel, winner, torch.full_like(winner, -1))



class PDMScorerTorch:
    """Torch mirror of ``pdm_score.PDMScorer``, device-agnostic, float64."""

    def __init__(self, proposal_sampling, config=None, vehicle_parameters=None):
        from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters

        from navsim.agents.chainflow_vla.utils.pdm_score import PDMScorerConfig

        self.proposal_sampling = proposal_sampling
        self._config = config if config is not None else PDMScorerConfig()
        self._vehicle_parameters = (
            vehicle_parameters if vehicle_parameters is not None else get_pacifica_parameters()
        )

    def score(
        self,
        states: np.ndarray,
        bundle: ScoreBundle,
        centerline,
        device: Optional[torch.device] = None,
    ) -> Dict[str, np.ndarray]:
        """``score_tensors`` brought back to host, i.e. what ``get_sub_score`` returns."""
        return {
            name: tensor.cpu().numpy()
            for name, tensor in self.score_tensors(
                states, bundle, self.host_metrics(states, centerline), device
            ).items()
        }

    def host_metrics(self, states: np.ndarray, centerline) -> Dict[str, np.ndarray]:
        """The two metrics that never reach the device: shapely's projection and scipy's savgol.

        Both are pure numpy and both scale with the proposal count, so running them where the
        geometry runs means running them in the driver's serial per-sample loop. They belong beside
        ``simulate`` in the Ray worker, where samples are parallel.
        """
        return {
            "progress_raw": self._progress(states, centerline),
            "comfort": np.all(
                ego_is_comfortable(
                    states,
                    np.arange(0, states.shape[1]).astype(np.float64)
                    * self.proposal_sampling.interval_length,
                ),
                axis=-1,
            ),
        }

    def score_tensors(
        self,
        states: np.ndarray,
        bundle: ScoreBundle,
        host: Dict[str, np.ndarray],
        device: Optional[torch.device] = None,
    ) -> Dict[str, torch.Tensor]:
        """Scores proposals and assembles exactly the four arrays ``get_sub_score`` returns."""
        n_poses = self.proposal_sampling.num_poses
        n_time = n_poses + 1
        assert states.ndim == 3 and states.shape[1] == n_time and states.shape[2] == StateIndex.size()
        # TTC reads the occupancy map at time_idx + max(FUTURE_TIME_IDCS).
        assert bundle.n_obs >= n_time + max(FUTURE_TIME_IDCS), (
            f"ScoreBundle has {bundle.n_obs} observation steps, TTC needs "
            f"{n_time + max(FUTURE_TIME_IDCS)}."
        )

        device = device or bundle.agent_corners.device
        bundle = bundle if bundle.agent_corners.device == device else bundle.to(device)

        state_tensor = torch.as_tensor(states, dtype=torch.float64).to(device, non_blocking=True)
        n_proposals = state_tensor.shape[0]

        ego_coords = _ego_coords(
            state_tensor,
            self._vehicle_parameters.half_length,
            self._vehicle_parameters.half_width,
            self._vehicle_parameters.rear_axle_to_center,
        )
        speeds = torch.hypot(
            state_tensor[..., StateIndex.VELOCITY_X], state_tensor[..., StateIndex.VELOCITY_Y]
        )

        ego_areas = self._ego_areas(ego_coords, bundle, n_proposals, n_time)
        collision_scores, collision_time_idcs, collision_uid = self._no_at_fault_collision(
            ego_coords, ego_areas, state_tensor, speeds, bundle
        )
        ttc_scores, ttc_time_idcs, ttc_uid = self._ttc(
            ego_coords, ego_areas, state_tensor, speeds, bundle
        )
        drivable_area_scores = torch.where(
            ego_areas[:, :, EgoAreaIndex.NON_DRIVABLE_AREA].any(dim=-1),
            torch.zeros((), dtype=torch.float64, device=device),
            torch.ones((), dtype=torch.float64, device=device),
        )
        driving_direction_scores = self._driving_direction(ego_coords, ego_areas)

        multi_metrics = torch.stack([collision_scores, drivable_area_scores], dim=0)
        weighted_metrics = torch.zeros((len(WeightedMetricIndex), n_proposals), dtype=torch.float64, device=device)
        weighted_metrics[WeightedMetricIndex.TTC] = ttc_scores
        weighted_metrics[WeightedMetricIndex.DRIVING_DIRECTION] = driving_direction_scores
        weighted_metrics[WeightedMetricIndex.COMFORTABLE] = torch.as_tensor(
            host["comfort"].astype(np.float64)
        ).to(device, non_blocking=True)
        progress_raw = torch.as_tensor(host["progress_raw"]).to(device, non_blocking=True)

        final_scores, progress_scores = self._aggregate(
            multi_metrics, weighted_metrics, progress_raw, bundle.pdm_progress
        )
        weighted_metrics[WeightedMetricIndex.PROGRESS] = progress_scores

        key_agent_corners, key_agent_labels = self._key_agents(
            bundle, collision_time_idcs, collision_uid, ttc_time_idcs, ttc_uid, n_poses
        )

        scores = torch.stack(
            [
                multi_metrics[MultiMetricIndex.NO_COLLISION],
                multi_metrics[MultiMetricIndex.DRIVABLE_AREA],
                weighted_metrics[WeightedMetricIndex.PROGRESS],
                weighted_metrics[WeightedMetricIndex.TTC],
                weighted_metrics[WeightedMetricIndex.COMFORTABLE],
                weighted_metrics[WeightedMetricIndex.DRIVING_DIRECTION],
                final_scores,
            ],
            dim=-1,
        )

        if _counting_enabled():
            TIE_COUNTS["samples"] += 1

        return {
            "scores": scores,
            "key_agent_corners": key_agent_corners,
            "key_agent_labels": key_agent_labels,
            "ego_areas": ego_areas[:, 1:, 1:],
        }

    # ------------------------------------------------------------------ metrics

    def _progress(self, states: np.ndarray, centerline) -> np.ndarray:
        """``LineString.project`` on the first and last ego center, batched into one shapely call."""
        headings = states[..., StateIndex.HEADING]
        cos, sin = np.cos(headings), np.sin(headings)
        rear_axle_to_center = self._vehicle_parameters.rear_axle_to_center
        centers = states[..., StateIndex.POINT] + np.stack(
            [rear_axle_to_center * cos, rear_axle_to_center * sin], axis=-1
        )
        endpoints = np.stack([centers[:, 0], centers[:, -1]], axis=1)
        with np.errstate(invalid="ignore"):
            projected = shapely.line_locate_point(
                centerline, creation.points(endpoints.reshape(-1, 2))
            ).reshape(-1, 2)
        return np.clip(projected[:, 1] - projected[:, 0], a_min=0, a_max=None)

    def _ego_areas(
        self, ego_coords: torch.Tensor, bundle: ScoreBundle, n_proposals: int, n_time: int
    ) -> torch.Tensor:
        n_points = len(BBCoordsIndex)
        inside = _points_in_polygons(ego_coords.reshape(-1, 2), bundle)
        inside = inside.reshape(n_proposals, n_time, n_points, bundle.n_polygons)

        corners_in = inside[:, :, :-1]  # ignore the center coordinate
        center_in = inside[:, :, -1]

        lane = bundle.polygon_is_lane
        corners_in_lane = corners_in[..., lane].sum(dim=-2)  # (P, T, n_lane) corner count per lane
        multiple_lanes = ((corners_in_lane > 0).sum(dim=-1) > 1) & (corners_in_lane != 4).all(dim=-1)

        drivable = bundle.polygon_is_drivable_area
        non_drivable = (corners_in[..., drivable].any(dim=-1).sum(dim=-1)) < 4

        oncoming = center_in[..., bundle.polygon_is_on_route_lane].sum(dim=-1) == 0

        ego_areas = torch.zeros(
            (n_proposals, n_time, len(EgoAreaIndex)), dtype=torch.bool, device=ego_coords.device
        )
        ego_areas[..., EgoAreaIndex.MULTIPLE_LANES] = multiple_lanes
        ego_areas[..., EgoAreaIndex.NON_DRIVABLE_AREA] = non_drivable
        ego_areas[..., EgoAreaIndex.ONCOMING_TRAFFIC] = oncoming
        return ego_areas

    def _no_at_fault_collision(
        self,
        ego_coords: torch.Tensor,
        ego_areas: torch.Tensor,
        states: torch.Tensor,
        speeds: torch.Tensor,
        bundle: ScoreBundle,
    ):
        device = ego_coords.device
        n_proposals, n_time = states.shape[0], states.shape[1]
        n_agents = bundle.n_agents

        ego_boxes = ego_coords[:, :, :4].unsqueeze(2)  # (P, T, 1, 4, 2)
        agent_boxes = bundle.agent_corners[:n_time].unsqueeze(0)  # (1, T, N, 4, 2)
        intersects = _boxes_intersect(ego_boxes, agent_boxes) & bundle.agent_mask[:n_time].unsqueeze(0)

        uid = bundle.agent_uid[:n_time].unsqueeze(0).expand(n_proposals, n_time, n_agents)
        is_red_light = bundle.uid_is_red_light[uid]
        valid = intersects & ~is_red_light

        is_ego_stopped = speeds <= COLLISION_EGO_STOPPED_SPEED  # (P, T)
        is_track_stopped = bundle.uid_is_track_stopped[uid]

        angle = _relative_angle(
            bundle.agent_centroids[:n_time].unsqueeze(0),
            states[..., StateIndex.POINT].unsqueeze(2),
            states[..., StateIndex.HEADING].unsqueeze(-1),
        )
        is_behind = angle > BEHIND_ANGLE

        is_active = ~is_ego_stopped.unsqueeze(-1) & ~is_track_stopped & ~is_behind
        # The front-bumper test was the last `elif`, so it only ran for pairs reaching it -- but it is
        # only ever read under `is_active`, so evaluating it densely changes nothing.
        front_bumper = ego_coords[:, :, [BBCoordsIndex.FRONT_LEFT, BBCoordsIndex.FRONT_RIGHT]].unsqueeze(2)
        hits_front = _segment_intersects_box(front_bumper, agent_boxes)

        at_fault = (
            (~is_ego_stopped.unsqueeze(-1) & is_track_stopped) | (is_active & hits_front)
        ) | (
            (
                ego_areas[..., EgoAreaIndex.MULTIPLE_LANES] | ego_areas[..., EgoAreaIndex.NON_DRIVABLE_AREA]
            ).unsqueeze(-1)
            & (is_active & ~hits_front)
        )

        if _counting_enabled():
            TIE_COUNTS["collision_angle_near_threshold"] += int(
                (valid & ((angle - BEHIND_ANGLE).abs() < _NEAR_THRESHOLD)).sum()
            )

        order = (
            torch.arange(n_time, dtype=torch.float64, device=device)
            .view(1, n_time, 1)
            .expand(n_proposals, n_time, n_agents)
        )
        sentinel = float(n_time + 1)
        first_fault = _first_order_per_uid(
            order, uid, valid & at_fault, n_proposals, bundle.n_uids, sentinel
        )
        first_clean = _first_order_per_uid(
            order, uid, valid & ~at_fault, n_proposals, bundle.n_uids, sentinel
        )
        # A pair is evaluated until the token's first not-at-fault hit silences it, so a collision is
        # recorded iff the first at-fault hit comes strictly earlier.
        recorded_uid = first_fault < first_clean

        per_uid_score = torch.where(
            bundle.uid_is_agent_type,
            torch.zeros((), dtype=torch.float64, device=device),
            torch.full((), 0.5, dtype=torch.float64, device=device),
        ).expand(n_proposals, bundle.n_uids)
        scores = torch.where(
            recorded_uid, per_uid_score, torch.ones((), dtype=torch.float64, device=device)
        ).amin(dim=1)
        time_idcs = torch.where(
            recorded_uid, first_fault, torch.full_like(first_fault, float("inf"))
        ).amin(dim=1)

        tree_rank = bundle.agent_tree_rank[:n_time].unsqueeze(0).to(torch.float64).expand(
            n_proposals, n_time, n_agents
        )
        recorded_pair = valid & at_fault & (order < first_clean.gather(1, uid.reshape(n_proposals, -1)).reshape(uid.shape))
        key_sentinel = sentinel * _KEY_STRIDE
        first_uid = _first_recorded_uid(
            order * _KEY_STRIDE + tree_rank, uid, recorded_pair, n_proposals, key_sentinel
        )
        return scores, time_idcs, first_uid

    def _ttc(
        self,
        ego_coords: torch.Tensor,
        ego_areas: torch.Tensor,
        states: torch.Tensor,
        speeds: torch.Tensor,
        bundle: ScoreBundle,
    ):
        device = ego_coords.device
        n_proposals, n_time = states.shape[0], states.shape[1]
        n_agents = bundle.n_agents
        n_steps = len(FUTURE_TIME_IDCS)

        # `is_in_layer` sat behind a short-circuiting `or`, so it ran ~29 times per sample. Its value
        # only reaches the result where `~is_ahead & ~in_bad_area`, so computing it for every
        # (proposal, time) is equivalent and removes the loop.
        in_intersection = _points_in_polygons(
            states[..., StateIndex.POINT].reshape(-1, 2), bundle
        ).reshape(n_proposals, n_time, bundle.n_polygons)[..., bundle.polygon_is_intersection].any(dim=-1)

        dxy_per_s = torch.stack(
            [
                torch.cos(states[..., StateIndex.HEADING]) * speeds,
                torch.sin(states[..., StateIndex.HEADING]) * speeds,
            ],
            dim=-1,
        )  # (P, T, 2)

        in_bad_area = (
            ego_areas[..., EgoAreaIndex.MULTIPLE_LANES] | ego_areas[..., EgoAreaIndex.NON_DRIVABLE_AREA]
        )
        ego_xy = states[..., StateIndex.POINT]
        heading = states[..., StateIndex.HEADING]

        order_parts, uid_parts, valid_parts, infraction_parts, rank_parts = [], [], [], [], []
        near_threshold = 0
        for step_idx, future_time_idx in enumerate(FUTURE_TIME_IDCS):
            delta_t = float(future_time_idx) * self.proposal_sampling.interval_length
            projected = ego_coords[:, :, :4] + (dxy_per_s * delta_t).unsqueeze(-2)  # (P, T, 4, 2)

            # The agent set is the one at time_idx + future_time_idx, gathered per time step.
            observed = bundle.agent_corners[future_time_idx : future_time_idx + n_time]
            observed_mask = bundle.agent_mask[future_time_idx : future_time_idx + n_time]
            observed_centroids = bundle.agent_centroids[future_time_idx : future_time_idx + n_time]
            observed_uid = bundle.agent_uid[future_time_idx : future_time_idx + n_time]

            intersects = _boxes_intersect(
                projected.unsqueeze(2), observed.unsqueeze(0)
            ) & observed_mask.unsqueeze(0)

            angle = _relative_angle(
                observed_centroids.unsqueeze(0), ego_xy.unsqueeze(2), heading.unsqueeze(-1)
            )
            is_ahead = angle < AHEAD_ANGLE
            is_behind = angle > BEHIND_ANGLE
            infraction = is_ahead | (
                (in_bad_area | in_intersection).unsqueeze(-1) & ~is_behind
            )

            uid = observed_uid.unsqueeze(0).expand(n_proposals, n_time, n_agents)
            skipped = bundle.uid_is_red_light[uid] | (
                speeds < self._config.stopped_speed_threshold
            ).unsqueeze(-1)

            if _counting_enabled():
                close = ((angle - AHEAD_ANGLE).abs() < _NEAR_THRESHOLD) | (
                    (angle - BEHIND_ANGLE).abs() < _NEAR_THRESHOLD
                )
                near_threshold += int((intersects & ~skipped & close).sum())

            visit = (
                torch.arange(n_time, dtype=torch.float64, device=device).view(1, n_time, 1) * n_steps
                + step_idx
            ).expand(n_proposals, n_time, n_agents)
            order_parts.append(visit)
            uid_parts.append(uid)
            valid_parts.append(intersects & ~skipped)
            infraction_parts.append(infraction)
            rank_parts.append(
                bundle.agent_tree_rank[future_time_idx : future_time_idx + n_time]
                .unsqueeze(0)
                .to(torch.float64)
                .expand(n_proposals, n_time, n_agents)
            )

        order = torch.cat(order_parts, dim=-1)
        uid = torch.cat(uid_parts, dim=-1)
        valid = torch.cat(valid_parts, dim=-1)
        infraction = torch.cat(infraction_parts, dim=-1)
        tree_rank = torch.cat(rank_parts, dim=-1)

        sentinel = float(n_time * n_steps + 1)
        first_infraction = _first_order_per_uid(
            order, uid, valid & infraction, n_proposals, bundle.n_uids, sentinel
        )
        first_clean = _first_order_per_uid(
            order, uid, valid & ~infraction, n_proposals, bundle.n_uids, sentinel
        )
        recorded_uid = first_infraction < first_clean

        scores = torch.where(
            recorded_uid.any(dim=1),
            torch.zeros((), dtype=torch.float64, device=device),
            torch.ones((), dtype=torch.float64, device=device),
        )
        # _ttc_time_idcs stores the time index, not the visit order, and time is monotone in order.
        time_idcs = torch.where(
            recorded_uid,
            torch.div(first_infraction, n_steps, rounding_mode="floor"),
            torch.full_like(first_infraction, float("inf")),
        ).amin(dim=1)

        recorded_pair = valid & infraction & (
            order < first_clean.gather(1, uid.reshape(n_proposals, -1)).reshape(uid.shape)
        )
        key_sentinel = sentinel * _KEY_STRIDE
        first_uid = _first_recorded_uid(
            order * _KEY_STRIDE + tree_rank, uid, recorded_pair, n_proposals, key_sentinel
        )

        if _counting_enabled():
            TIE_COUNTS["ttc_angle_near_threshold"] += near_threshold
        return scores, time_idcs, first_uid

    def _driving_direction(self, ego_coords: torch.Tensor, ego_areas: torch.Tensor) -> torch.Tensor:
        device = ego_coords.device
        centers = ego_coords[:, :, BBCoordsIndex.CENTER]
        n_proposals, n_time = centers.shape[0], centers.shape[1]
        oncoming_progress = torch.zeros((n_proposals, n_time), dtype=torch.float64, device=device)
        oncoming_progress[:, 1:] = torch.linalg.norm(centers[:, 1:] - centers[:, :-1], dim=-1)
        oncoming_progress = torch.where(
            ego_areas[..., EgoAreaIndex.ONCOMING_TRAFFIC], oncoming_progress, 0.0
        )

        horizon = int(self._config.driving_direction_horizon / self.proposal_sampling.interval_length)
        # Sum over [max(0, t - horizon), t]. The leading zeros make the short windows at t < horizon
        # sum to the same value as the original's truncated slices.
        padded = torch.cat(
            [torch.zeros((n_proposals, horizon), dtype=torch.float64, device=device), oncoming_progress],
            dim=-1,
        )
        progress = padded.unfold(-1, horizon + 1, 1).sum(dim=-1).amax(dim=-1)

        scores = torch.where(
            progress < self._config.driving_direction_violation_threshold,
            torch.full((), 0.5, dtype=torch.float64, device=device),
            torch.zeros((), dtype=torch.float64, device=device),
        )
        scores = torch.where(
            progress < self._config.driving_direction_compliance_threshold,
            torch.ones((), dtype=torch.float64, device=device),
            scores,
        )
        return scores

    def _aggregate(
        self,
        multi_metrics: torch.Tensor,
        weighted_metrics: torch.Tensor,
        progress_raw: torch.Tensor,
        pdm_progress: torch.Tensor,
    ):
        multiplicative = multi_metrics.prod(dim=0)
        raw_progress = progress_raw * multiplicative
        # Fork-specific: elementwise against the cached PDM-Closed progress, where upstream takes the
        # max across proposals. Getting this wrong shifted final_score by 0.28 once already.
        max_raw_progress = torch.maximum(raw_progress, pdm_progress)
        fast = max_raw_progress > self._config.progress_distance_threshold

        normalized = torch.ones_like(raw_progress)
        normalized = torch.where(fast, raw_progress / max_raw_progress, normalized)
        normalized = torch.where(~fast & (multiplicative == 0), torch.zeros_like(normalized), normalized)

        weights = torch.as_tensor(
            self._config.weighted_metrics_array, dtype=torch.float64, device=multi_metrics.device
        )

        metrics = weighted_metrics.clone()
        metrics[WeightedMetricIndex.PROGRESS] = normalized
        weighted = (metrics * weights[..., None]).sum(dim=0) / weights.sum()
        return multiplicative * weighted, normalized

    def _key_agents(
        self,
        bundle: ScoreBundle,
        collision_time_idcs: torch.Tensor,
        collision_uid: torch.Tensor,
        ttc_time_idcs: torch.Tensor,
        ttc_uid: torch.Tensor,
        n_poses: int,
    ):
        """``get_sub_score``'s key-agent arrays: the winning token's box at every time up to the hit."""
        device = bundle.agent_corners.device
        n_proposals = int(collision_time_idcs.shape[0])
        n_agents = bundle.n_agents

        corners = torch.zeros((n_proposals, n_poses, 2, 4, 2), dtype=torch.float64, device=device)
        labels = torch.zeros((n_proposals, n_poses, 2), dtype=torch.bool, device=device)
        # `for time_idx in range(1, int(time_idcs) + 1)`, so slot t of the output is time t + 1.
        time_idx = torch.arange(1, n_poses + 1, device=device)
        flat_corners = bundle.agent_corners.reshape(-1, 4, 2)

        for column, (time_limit, uid) in enumerate(
            ((collision_time_idcs, collision_uid), (ttc_time_idcs, ttc_uid))
        ):
            within = (uid >= 0).unsqueeze(-1) & (
                time_idx.to(torch.float64).unsqueeze(0) <= time_limit.unsqueeze(-1)
            )
            # uid_slot is -1 where the token is absent, which is the `col_token in tokens` guard.
            slot = bundle.uid_slot[time_idx][:, uid.clamp(min=0)].transpose(0, 1)
            present = within & (slot >= 0)
            gathered = flat_corners[
                (time_idx.unsqueeze(0) * n_agents + slot.clamp(min=0)).reshape(-1)
            ].reshape(n_proposals, n_poses, 4, 2)
            corners[:, :, column] = torch.where(present[..., None, None], gathered, 0.0)
            labels[:, :, column] = present

        # The original translates and rotates the whole array, so the untouched zeros become
        # -origin rotated into the ego frame rather than staying zero. Reproduce that.
        origin_x, origin_y, theta = bundle.rear_axle[0], bundle.rear_axle[1], bundle.rear_axle[2]
        cos, sin = torch.cos(theta), torch.sin(theta)
        x = corners[..., 0] - origin_x
        y = corners[..., 1] - origin_y
        return torch.stack([x * cos + y * sin, -x * sin + y * cos], dim=-1), labels


def get_sub_score_torch(metric_cache, poses, test: bool = False, device=None):
    """``pdm_score.get_sub_score`` with the scoring half replaced by ``PDMScorerTorch``.

    Cache loading, ``transform`` and ``simulate`` stay on the numpy path so a diff against the golden
    isolates the port. Only for validation and profiling -- training gets its bundle from the
    dataloader and never touches lzma in the step.
    """
    import lzma
    import pickle

    from navsim.agents.chainflow_vla.utils import pdm_score as pdm_score_numpy
    from navsim.agents.chainflow_vla.utils.pdm_score_bundle import build_score_bundle
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import transform_trajectories_as_array

    with lzma.open(metric_cache, "rb") as handle:
        metric_cache = pickle.load(handle)

    trajectory_states = transform_trajectories_as_array(
        np.asarray(poses),
        metric_cache.ego_state,
        Trajectory(np.asarray(poses[0])).trajectory_sampling,
        pdm_score_numpy.simulator.proposal_sampling,
    )
    simulated_states = pdm_score_numpy.simulator.simulate_proposals(
        trajectory_states, metric_cache.ego_state
    )

    bundle = build_score_bundle(metric_cache)
    scorer = PDMScorerTorch(pdm_score_numpy.proposal_sampling, pdm_score_numpy.config)
    if device is not None:
        bundle = bundle.to(device)
    arrays = scorer.score(simulated_states, bundle, metric_cache.centerline, device=device)
    if test:
        arrays["key_agent_corners"][:] = 0.0
        arrays["key_agent_labels"][:] = False
    return (
        arrays["scores"],
        arrays["key_agent_corners"],
        arrays["key_agent_labels"],
        arrays["ego_areas"],
    )
