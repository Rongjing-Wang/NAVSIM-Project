# ------------------------------------------------------------------------
# Copyright (c) 2026 AFARI-Model. All Rights Reserved.
# ------------------------------------------------------------------------
"""Flattens a decoded metric cache into dense tensors the torch scorer can consume.

The shapely objects in a metric cache (STRtrees, Polygons, LineStrings) cannot cross to a GPU, and
rebuilding them per proposal is most of what the CPU scorer spends its time on. Everything the
scorer actually reads out of them is fixed per token -- corner coordinates, centroids, polygon
rings, a few per-track booleans -- so it can be extracted once, in a dataloader worker, and shipped
as tensors.

Everything is float64. The cached map polygons are stored as float32 but GEOS promotes them to
double internally, so float64 is what shapely is being fed today; float32 here would not be an
equivalence test of the same computation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import shapely
import torch
from nuplan.common.actor_state.tracked_objects_types import AGENT_TYPES
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.planning.simulation.observation.idm.utils import is_track_stopped

# Corner order is whatever GEOS stores for the ring, which is what get_sub_score reads back via
# `boundary.xy` for key_agent_corners -- so read it from GEOS rather than rebuilding it.
_BOX_RING_COORDS = 5

_DRIVABLE_AREA_LAYERS = (
    SemanticMapLayer.ROADBLOCK,
    SemanticMapLayer.INTERSECTION,
    SemanticMapLayer.DRIVABLE_AREA,
    SemanticMapLayer.CARPARK_AREA,
)
_LANE_LAYERS = (SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR)


@dataclass
class ScoreBundle:
    """Dense per-sample geometry for the torch scorer. All float tensors are float64."""

    # --- forecast observation, padded over agents ---
    agent_corners: torch.Tensor  # (n_obs, n_agents, 4, 2)
    agent_centroids: torch.Tensor  # (n_obs, n_agents, 2)
    agent_mask: torch.Tensor  # (n_obs, n_agents) bool
    agent_uid: torch.Tensor  # (n_obs, n_agents) int64, index into the per-token axis
    agent_tree_rank: torch.Tensor  # (n_obs, n_agents) int64, STRtree leaf order, n_agents when padded
    uid_slot: torch.Tensor  # (n_obs, n_uids) int64, agent slot of a uid at a time, else -1
    uid_is_agent_type: torch.Tensor  # (n_uids,) bool
    uid_is_track_stopped: torch.Tensor  # (n_uids,) bool
    uid_is_red_light: torch.Tensor  # (n_uids,) bool

    # --- drivable area polygons, as a flat edge list ---
    edge_xy: torch.Tensor  # (n_edges, 4) x1, y1, x2, y2
    polygon_edge_start: torch.Tensor  # (n_polygons,) int64, first edge of the polygon in edge_xy
    polygon_edge_count: torch.Tensor  # (n_polygons,) int64
    polygon_aabb: torch.Tensor  # (n_polygons, 4) min_x, min_y, max_x, max_y
    polygon_is_drivable_area: torch.Tensor  # (n_polygons,) bool
    polygon_is_lane: torch.Tensor  # (n_polygons,) bool
    polygon_is_on_route_lane: torch.Tensor  # (n_polygons,) bool
    polygon_is_intersection: torch.Tensor  # (n_polygons,) bool

    # --- centerline ---
    centerline_xy: torch.Tensor  # (n_centerline, 2)

    # --- scalars ---
    pdm_progress: torch.Tensor  # (1,)
    rear_axle: torch.Tensor  # (3,) x, y, heading of the initial ego state

    def to(self, device: torch.device | str) -> "ScoreBundle":
        moved = {
            name: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
            for name, value in vars(self).items()
        }
        return ScoreBundle(**moved)

    @classmethod
    def from_arrays(cls, arrays: Dict[str, np.ndarray]) -> "ScoreBundle":
        """Wraps the output of ``build_score_bundle_arrays`` without copying.

        The split exists so the CPU half can run somewhere the GPU is not: a Ray worker or a
        dataloader worker ships plain arrays, which pickle as buffers, and the driver wraps them.
        """
        return cls(**{name: torch.from_numpy(np.ascontiguousarray(arrays[name])) for name in arrays})

    @property
    def n_obs(self) -> int:
        return int(self.agent_corners.shape[0])

    @property
    def n_agents(self) -> int:
        return int(self.agent_corners.shape[1])

    @property
    def n_uids(self) -> int:
        return int(self.uid_is_agent_type.shape[0])

    @property
    def n_polygons(self) -> int:
        return int(self.polygon_is_drivable_area.shape[0])


def _tree_rank(occupancy_map, n_geometries: int) -> np.ndarray:
    """Position of each geometry in the order ``STRtree.query`` returns hits.

    ``proposal_fault_collided_track_ids[0]`` is whichever intersecting agent shapely reported first,
    so reproducing that choice needs shapely's order. That order is the tree's leaf visit order and is
    a permutation of the slots that does not depend on the query geometry (verified over random trees
    and queries), so one full-cover query per time step recovers it.
    """
    covering = shapely.box(-1e9, -1e9, 1e9, 1e9)
    order = occupancy_map._str_tree.query(np.asarray([covering], dtype=object))[1]
    if len(order) != n_geometries:
        raise ValueError(
            f"Full-cover STRtree query returned {len(order)} of {n_geometries} geometries, so the "
            "leaf order could not be recovered."
        )
    rank = np.empty(n_geometries, dtype=np.int64)
    rank[order] = np.arange(n_geometries, dtype=np.int64)
    return rank


def _agent_arrays(observation, n_obs: int):
    """Corner coordinates, centroids and per-token booleans of the forecast occupancy maps."""
    token_to_uid: Dict[str, int] = {}
    corner_rows: List[np.ndarray] = []
    centroid_rows: List[np.ndarray] = []
    uid_rows: List[np.ndarray] = []
    rank_rows: List[np.ndarray] = []

    for time_idx in range(n_obs):
        occupancy_map = observation[time_idx]
        geometries = occupancy_map._geometries
        if len(geometries) == 0:
            corner_rows.append(np.zeros((0, 4, 2), dtype=np.float64))
            centroid_rows.append(np.zeros((0, 2), dtype=np.float64))
            uid_rows.append(np.zeros(0, dtype=np.int64))
            rank_rows.append(np.zeros(0, dtype=np.int64))
            continue

        geometry_array = np.asarray(geometries, dtype=object)
        coordinates = shapely.get_coordinates(geometry_array)
        if coordinates.shape[0] != len(geometries) * _BOX_RING_COORDS:
            raise ValueError(
                "ScoreBundle expects every forecast geometry to be a 4-corner oriented box; got "
                f"{coordinates.shape[0]} coordinates for {len(geometries)} geometries at t={time_idx}. "
                "Red-light polygons would look like this, and the training cache is not supposed to "
                "contain any."
            )
        corner_rows.append(coordinates.reshape(len(geometries), _BOX_RING_COORDS, 2)[:, :4])
        centroid_rows.append(shapely.get_coordinates(shapely.centroid(geometry_array)))
        rank_rows.append(_tree_rank(occupancy_map, len(geometries)))

        uids = np.empty(len(geometries), dtype=np.int64)
        for slot, token in enumerate(occupancy_map.tokens):
            uid = token_to_uid.get(token)
            if uid is None:
                uid = len(token_to_uid)
                token_to_uid[token] = uid
            uids[slot] = uid
        uid_rows.append(uids)

    n_agents = max(1, max(len(row) for row in uid_rows))
    n_uids = max(1, len(token_to_uid))

    agent_corners = np.zeros((n_obs, n_agents, 4, 2), dtype=np.float64)
    agent_centroids = np.zeros((n_obs, n_agents, 2), dtype=np.float64)
    agent_mask = np.zeros((n_obs, n_agents), dtype=bool)
    agent_uid = np.zeros((n_obs, n_agents), dtype=np.int64)
    # Padded slots rank last so they can never win the first-recorded-pair comparison.
    agent_tree_rank = np.full((n_obs, n_agents), n_agents, dtype=np.int64)
    uid_slot = np.full((n_obs, n_uids), -1, dtype=np.int64)

    for time_idx, (corners, centroids, uids, ranks) in enumerate(
        zip(corner_rows, centroid_rows, uid_rows, rank_rows)
    ):
        count = len(uids)
        agent_corners[time_idx, :count] = corners
        agent_centroids[time_idx, :count] = centroids
        agent_mask[time_idx, :count] = True
        agent_uid[time_idx, :count] = uids
        agent_tree_rank[time_idx, :count] = ranks
        uid_slot[time_idx, uids] = np.arange(count, dtype=np.int64)

    unique_objects = observation.unique_objects
    red_light_token = observation.red_light_token
    uid_is_agent_type = np.zeros(n_uids, dtype=bool)
    uid_is_track_stopped = np.zeros(n_uids, dtype=bool)
    uid_is_red_light = np.zeros(n_uids, dtype=bool)
    for token, uid in token_to_uid.items():
        tracked_object = unique_objects[token]
        uid_is_agent_type[uid] = tracked_object.tracked_object_type in AGENT_TYPES
        uid_is_track_stopped[uid] = is_track_stopped(tracked_object)
        uid_is_red_light[uid] = red_light_token in token

    return (
        agent_corners,
        agent_centroids,
        agent_mask,
        agent_uid,
        agent_tree_rank,
        uid_slot,
        uid_is_agent_type,
        uid_is_track_stopped,
        uid_is_red_light,
    )


def _polygon_arrays(drivable_area_map, route_lane_ids):
    """Drivable-area rings as one flat edge buffer plus the per-polygon layer masks."""
    geometries = np.asarray(drivable_area_map._geometries, dtype=object)
    n_polygons = len(geometries)
    if n_polygons == 0:
        return (
            np.zeros((0, 4), dtype=np.float64),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            np.zeros((0, 4), dtype=np.float64),
            np.zeros(0, dtype=bool),
            np.zeros(0, dtype=bool),
            np.zeros(0, dtype=bool),
            np.zeros(0, dtype=bool),
        )

    coordinates = shapely.get_coordinates(geometries)
    ring_lengths = shapely.get_num_coordinates(geometries)
    ends = np.cumsum(ring_lengths)
    starts = ends - ring_lengths

    # Rings are closed, so consecutive coordinate pairs inside a ring are exactly its edges.
    edge_keep = np.ones(len(coordinates), dtype=bool)
    edge_keep[ends - 1] = False
    edge_from = np.flatnonzero(edge_keep)
    edge_xy = np.concatenate([coordinates[edge_from], coordinates[edge_from + 1]], axis=-1)
    del starts

    # Edges are grouped by polygon in ring order, so a polygon's edges are a contiguous slice. The
    # AABB is what lets the scorer skip a polygon's edges entirely; shapely.bounds is the same
    # envelope the STRtree prefilters on, and tools/bench_points_in_polygons.py checked on real
    # caches that the inclusive comparison is bit-identical to testing every pair.
    polygon_edge_count = (ring_lengths - 1).astype(np.int64)
    polygon_edge_start = np.concatenate(
        [np.zeros(1, dtype=np.int64), np.cumsum(polygon_edge_count)[:-1]]
    )
    assert polygon_edge_count.sum() == len(edge_xy)
    polygon_aabb = shapely.bounds(geometries).astype(np.float64, copy=False)

    map_types = drivable_area_map.map_types
    tokens = drivable_area_map.tokens
    route_lane_ids = set(route_lane_ids)
    polygon_is_drivable_area = np.array([t in _DRIVABLE_AREA_LAYERS for t in map_types], dtype=bool)
    polygon_is_lane = np.array([t in _LANE_LAYERS for t in map_types], dtype=bool)
    polygon_is_intersection = np.array(
        [t == SemanticMapLayer.INTERSECTION for t in map_types], dtype=bool
    )
    polygon_is_on_route_lane = polygon_is_lane & np.array(
        [token in route_lane_ids for token in tokens], dtype=bool
    )

    return (
        edge_xy,
        polygon_edge_start,
        polygon_edge_count,
        polygon_aabb,
        polygon_is_drivable_area,
        polygon_is_lane,
        polygon_is_on_route_lane,
        polygon_is_intersection,
    )


def build_score_bundle_arrays(metric_cache, n_obs: Optional[int] = None) -> Dict[str, np.ndarray]:
    """Extracts everything the torch scorer reads from a decoded ``MetricCache``, as numpy."""
    observation = metric_cache.observation
    if n_obs is None:
        n_obs = len(observation._global_to_local_idcs)

    (
        agent_corners,
        agent_centroids,
        agent_mask,
        agent_uid,
        agent_tree_rank,
        uid_slot,
        uid_is_agent_type,
        uid_is_track_stopped,
        uid_is_red_light,
    ) = _agent_arrays(observation, n_obs)

    (
        edge_xy,
        polygon_edge_start,
        polygon_edge_count,
        polygon_aabb,
        polygon_is_drivable_area,
        polygon_is_lane,
        polygon_is_on_route_lane,
        polygon_is_intersection,
    ) = _polygon_arrays(metric_cache.drivable_area_map, metric_cache.route_lane_ids)

    centerline = getattr(metric_cache.centerline, "linestring", metric_cache.centerline)
    centerline_xy = shapely.get_coordinates(centerline).astype(np.float64, copy=False)

    rear_axle = metric_cache.ego_state.rear_axle
    return {
        "agent_corners": agent_corners,
        "agent_centroids": agent_centroids,
        "agent_mask": agent_mask,
        "agent_uid": agent_uid,
        "agent_tree_rank": agent_tree_rank,
        "uid_slot": uid_slot,
        "uid_is_agent_type": uid_is_agent_type,
        "uid_is_track_stopped": uid_is_track_stopped,
        "uid_is_red_light": uid_is_red_light,
        "edge_xy": edge_xy,
        "polygon_edge_start": polygon_edge_start,
        "polygon_edge_count": polygon_edge_count,
        "polygon_aabb": polygon_aabb,
        "polygon_is_drivable_area": polygon_is_drivable_area,
        "polygon_is_lane": polygon_is_lane,
        "polygon_is_on_route_lane": polygon_is_on_route_lane,
        "polygon_is_intersection": polygon_is_intersection,
        "centerline_xy": centerline_xy,
        "pdm_progress": np.atleast_1d(np.asarray(metric_cache.pdm_progress, dtype=np.float64)),
        "rear_axle": np.array([rear_axle.x, rear_axle.y, rear_axle.heading], dtype=np.float64),
    }


def build_score_bundle(metric_cache, n_obs: Optional[int] = None) -> ScoreBundle:
    """Extracts everything the torch scorer reads from a decoded ``MetricCache``."""
    return ScoreBundle.from_arrays(build_score_bundle_arrays(metric_cache, n_obs))
