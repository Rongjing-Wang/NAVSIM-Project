# ------------------------------------------------------------------------
# Copyright (c) 2026 AFARI-Model. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from NAVSIM (https://github.com/valeoai/DrivoR)
# Copyright (c) Valeoai-Model. All Rights Reserved.
# ------------------------------------------------------------------------

from typing import List, Optional
from dataclasses import dataclass
import copy

import numpy as np
import numpy.typing as npt
import shapely
from shapely import Point, creation

from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.actor_state.tracked_objects_types import AGENT_TYPES
from nuplan.common.actor_state.vehicle_parameters import VehicleParameters, get_pacifica_parameters
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.planning.simulation.observation.idm.utils import is_track_stopped
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

from navsim.planning.simulation.planner.pdm_planner.observation.pdm_observation import PDMObservation
from navsim.planning.simulation.planner.pdm_planner.observation.pdm_occupancy_map import PDMDrivableMap
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import ego_is_comfortable
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_path import PDMPath
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import (
    coords_array_to_polygon_array,
    state_array_to_coords_array,
)
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import (
    BBCoordsIndex,
    EgoAreaIndex,
    MultiMetricIndex,
    StateIndex,
    WeightedMetricIndex,
)


@dataclass
class PDMScorerConfig:
    # weighted metric weights
    progress_weight: float = 5.0
    ttc_weight: float = 5.0
    comfortable_weight: float = 2.0
    driving_direction_weight: float = 0.0

    # thresholds
    driving_direction_horizon: float = 1.0  # [s] (driving direction)
    driving_direction_compliance_threshold: float = 2.0  # [m] (driving direction)
    driving_direction_violation_threshold: float = 6.0  # [m] (driving direction)
    stopped_speed_threshold: float = 5e-03  # [m/s] (ttc)
    progress_distance_threshold: float = 5.0  # [m] (progress)

    @property
    def weighted_metrics_array(self) -> npt.NDArray[np.float64]:
        weighted_metrics = np.zeros(len(WeightedMetricIndex), dtype=np.float64)
        weighted_metrics[WeightedMetricIndex.PROGRESS] = self.progress_weight
        weighted_metrics[WeightedMetricIndex.TTC] = self.ttc_weight
        weighted_metrics[WeightedMetricIndex.COMFORTABLE] = self.comfortable_weight
        weighted_metrics[WeightedMetricIndex.DRIVING_DIRECTION] = self.driving_direction_weight
        return weighted_metrics


class PDMScorer:
    """Class to score proposals in PDM pipeline. Re-implements nuPlan's closed-loop metrics."""

    def __init__(
            self,
            proposal_sampling: TrajectorySampling,
            config: PDMScorerConfig = PDMScorerConfig(),
            vehicle_parameters: VehicleParameters = get_pacifica_parameters(),
    ):
        """
        Constructor of PDMScorer
        :param proposal_sampling: Sampling parameters for proposals
        """
        self.proposal_sampling = proposal_sampling
        self._config = config
        self._vehicle_parameters = vehicle_parameters

        # lazy loaded
        self._observation: Optional[PDMObservation] = None
        self._centerline: Optional[PDMPath] = None
        self._route_lane_ids: Optional[List[str]] = None
        self._drivable_area_map: Optional[PDMDrivableMap] = None

        self._num_proposals: Optional[int] = None
        self._states: Optional[npt.NDArray[np.float64]] = None
        self._ego_coords: Optional[npt.NDArray[np.float64]] = None
        self._ego_polygons: Optional[npt.NDArray[np.object_]] = None

        self._ego_areas: Optional[npt.NDArray[np.bool_]] = None

        self._multi_metrics: Optional[npt.NDArray[np.float64]] = None
        self._weighted_metrics: Optional[npt.NDArray[np.float64]] = None
        self._progress_raw: Optional[npt.NDArray[np.float64]] = None

        self._collision_time_idcs: Optional[npt.NDArray[np.float64]] = None
        self._ttc_time_idcs: Optional[npt.NDArray[np.float64]] = None

    def time_to_at_fault_collision(self, proposal_idx: int) -> float:
        """
        Returns time to at-fault collision for given proposal
        :param proposal_idx: index for proposal
        :return: time to infraction
        """
        return self._collision_time_idcs[proposal_idx] * self.proposal_sampling.interval_length

    def time_to_ttc_infraction(self, proposal_idx: int) -> float:
        """
        Returns time to ttc infraction for given proposal
        :param proposal_idx: index for proposal
        :return: time to infraction
        """
        return self._ttc_time_idcs[proposal_idx] * self.proposal_sampling.interval_length

    def score_proposals(
            self,
            states: npt.NDArray[np.float64],
            observation: PDMObservation,
            centerline: PDMPath,
            route_lane_ids: List[str],
            drivable_area_map: PDMDrivableMap,
            pdm_progress
    ) -> npt.NDArray[np.float64]:
        """
        Scores proposal similar to nuPlan's closed-loop metrics
        :param states: array representation of simulated proposals
        :param observation: PDM's observation class
        :param centerline: path of the centerline
        :param route_lane_ids: list containing on-route lane ids
        :param drivable_area_map: Occupancy map of drivable are polygons
        :return: array containing score of each proposal
        """

        # initialize & lazy load class values
        self._reset(
            states,
            observation,
            centerline,
            route_lane_ids,
            drivable_area_map,
        )

        # fill value ego-area array (used in multiple metrics)
        self._calculate_ego_area()

        # 1. multiplicative metrics
        self._calculate_no_at_fault_collision()
        self._calculate_drivable_area_compliance()
        self._calculate_driving_direction_compliance()

        # 2. weighted metrics
        self._calculate_progress()
        # `except BaseException` is exactly what the original bare `except:` caught. Any torch port
        # has to reproduce this TTC = 2.0 fallback, so record how often (and why) it fires.
        try:
            self._calculate_ttc()
        except BaseException as exc:
            self._weighted_metrics[WeightedMetricIndex.TTC] = 2.0
            _log_ttc_fallback(exc)
        self._calculate_is_comfortable()
        self.pdm_progress = pdm_progress

        return self._aggregate_scores()

    def _aggregate_scores(self) -> npt.NDArray[np.float64]:
        """
        Aggregates metrics with multiplicative and weighted average.
        :return: array containing score of each proposal
        """

        # accumulate multiplicative metrics
        multiplicate_metric_scores = self._multi_metrics.prod(axis=0)

        # normalize and fill progress values
        raw_progress = self._progress_raw * multiplicate_metric_scores
        max_raw_progress = np.maximum(raw_progress, self.pdm_progress)

        fast_mask = max_raw_progress > self._config.progress_distance_threshold

        normalized_progress = np.ones([len(raw_progress)], dtype=np.float64)

        normalized_progress[fast_mask] = raw_progress[fast_mask] / max_raw_progress[fast_mask]
        normalized_progress[(~fast_mask) & (multiplicate_metric_scores == 0)] = 0
        self._weighted_metrics[WeightedMetricIndex.PROGRESS] = normalized_progress

        # accumulate weighted metrics
        weighted_metrics_array = self._config.weighted_metrics_array
        weighted_metric_scores = (self._weighted_metrics * weighted_metrics_array[..., None]).sum(axis=0)
        weighted_metric_scores /= weighted_metrics_array.sum()

        # calculate final scores
        final_scores = self._multi_metrics.prod(axis=0) * weighted_metric_scores

        return final_scores

    def _reset(
            self,
            states: npt.NDArray[np.float64],
            observation: PDMObservation,
            centerline: PDMPath,
            route_lane_ids: List[str],
            drivable_area_map: PDMDrivableMap,
    ) -> None:
        """
        Resets metric values and lazy loads input classes.
        :param states: array representation of simulated proposals
        :param observation: PDM's observation class
        :param centerline: path of the centerline
        :param route_lane_ids: list containing on-route lane ids
        :param drivable_area_map: Occupancy map of drivable are polygons
        """
        assert states.ndim == 3
        assert states.shape[1] == self.proposal_sampling.num_poses + 1
        assert states.shape[2] == StateIndex.size()

        self._observation = observation
        self._centerline = centerline
        self._route_lane_ids = route_lane_ids
        self._drivable_area_map = drivable_area_map

        self._num_proposals = states.shape[0]

        # save ego state values
        self._states = states

        # calculate coordinates of ego corners and center
        self._ego_coords = state_array_to_coords_array(states, self._vehicle_parameters)

        # initialize all ego polygons from corners
        self._ego_polygons = coords_array_to_polygon_array(self._ego_coords)

        # zero initialize all remaining arrays.
        self._ego_areas = np.zeros(
            (
                self._num_proposals,
                self.proposal_sampling.num_poses + 1,
                len(EgoAreaIndex),
            ),
            dtype=np.bool_,
        )
        self._multi_metrics = np.zeros((len(MultiMetricIndex), self._num_proposals), dtype=np.float64)
        self._weighted_metrics = np.zeros((len(WeightedMetricIndex), self._num_proposals), dtype=np.float64)
        self._progress_raw = np.zeros(self._num_proposals, dtype=np.float64)

        # initialize infraction arrays with infinity (meaning no infraction occurs)
        self._collision_time_idcs = np.zeros(self._num_proposals, dtype=np.float64)
        self._ttc_time_idcs = np.zeros(self._num_proposals, dtype=np.float64)
        self._collision_time_idcs.fill(np.inf)
        self._ttc_time_idcs.fill(np.inf)

    def _calculate_ego_area(self) -> None:
        """
        Determines the area of proposals over time.
        Areas are (1) in multiple lanes, (2) non-drivable area, or (3) oncoming traffic
        """

        n_proposals, n_horizon, n_points, _ = self._ego_coords.shape

        in_polygons = self._drivable_area_map.points_in_polygons(self._ego_coords)
        in_polygons = in_polygons.transpose(1, 2, 0, 3)  # shape: n_proposals, n_horizon, n_polygons, n_points

        drivable_area_idcs = self._drivable_area_map.get_indices_of_map_type(
            [
                SemanticMapLayer.ROADBLOCK,
                SemanticMapLayer.INTERSECTION,
                SemanticMapLayer.DRIVABLE_AREA,
                SemanticMapLayer.CARPARK_AREA,
            ]
        )

        drivable_lane_idcs = self._drivable_area_map.get_indices_of_map_type(
            [SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR]
        )

        drivable_on_route_idcs: List[int] = [
            idx for idx in drivable_lane_idcs if self._drivable_area_map.tokens[idx] in self._route_lane_ids
        ]  # index mask for on-route lanes

        corners_in_polygon = in_polygons[..., :-1]  # ignore center coordinate
        center_in_polygon = in_polygons[..., -1]  # only center

        # in_multiple_lanes: if
        # - more than one drivable polygon contains at least one corner
        # - no polygon contains all corners
        batch_multiple_lanes_mask = np.zeros((n_proposals, n_horizon), dtype=np.bool_)
        batch_multiple_lanes_mask = (corners_in_polygon[:, :, drivable_lane_idcs].sum(axis=-1) > 0).sum(axis=-1) > 1

        batch_not_single_lanes_mask = np.zeros((n_proposals, n_horizon), dtype=np.bool_)
        batch_not_single_lanes_mask = np.all(corners_in_polygon[:, :, drivable_lane_idcs].sum(axis=-1) != 4, axis=-1)

        multiple_lanes_mask = np.logical_and(batch_multiple_lanes_mask, batch_not_single_lanes_mask)
        self._ego_areas[multiple_lanes_mask, EgoAreaIndex.MULTIPLE_LANES] = True

        # in_nondrivable_area: if at least one corner is not within any drivable polygon
        batch_nondrivable_area_mask = np.zeros((n_proposals, n_horizon), dtype=np.bool_)
        batch_nondrivable_area_mask = (corners_in_polygon[:, :, drivable_area_idcs].sum(axis=-2) > 0).sum(axis=-1) < 4
        self._ego_areas[batch_nondrivable_area_mask, EgoAreaIndex.NON_DRIVABLE_AREA] = True

        # in_oncoming_traffic: if center not in any drivable polygon that is on-route
        batch_oncoming_traffic_mask = np.zeros((n_proposals, n_horizon), dtype=np.bool_)
        batch_oncoming_traffic_mask = center_in_polygon[..., drivable_on_route_idcs].sum(axis=-1) == 0
        self._ego_areas[batch_oncoming_traffic_mask, EgoAreaIndex.ONCOMING_TRAFFIC] = True

    def _calculate_no_at_fault_collision(self) -> None:
        """
        Re-implementation of nuPlan's at-fault collision metric.
        """
        no_collision_scores = np.ones(self._num_proposals, dtype=np.float64)

        self.proposal_collided_track_ids = {
            proposal_idx: copy.deepcopy(self._observation.collided_track_ids)
            for proposal_idx in range(self._num_proposals)
        }
        self.proposal_fault_collided_track_ids = {
            proposal_idx: copy.deepcopy(self._observation.collided_track_ids)
            for proposal_idx in range(self._num_proposals)
        }

        # Same shape as _calculate_ttc: gather the intersecting pairs in visit order, decide them all
        # with array ops, and leave only the collided-token bookkeeping in a loop. `get_collision_type`
        # was 23 of this method's 30 ms over 408 calls, and it is a speed test, a stopped-track test,
        # a relative angle and one front-bumper LineString intersection -- all batchable.
        pair_proposals: List[npt.NDArray[np.int64]] = []
        pair_times: List[npt.NDArray[np.int64]] = []
        pair_geometries: List[object] = []
        pair_tokens: List[str] = []

        for time_idx in range(self.proposal_sampling.num_poses + 1):
            occupancy_map = self._observation[time_idx]
            intersecting = occupancy_map.query(
                self._ego_polygons[:, time_idx], predicate="intersects"
            )
            if intersecting.shape[-1] == 0:
                continue
            pair_proposals.append(intersecting[0])
            pair_times.append(np.full(intersecting.shape[-1], time_idx, dtype=np.int64))
            for geometry_idx in intersecting[1]:
                pair_geometries.append(occupancy_map._geometries[geometry_idx])
                pair_tokens.append(occupancy_map.tokens[geometry_idx])

        if pair_tokens:
            n_pairs = len(pair_tokens)
            proposal_idcs = np.concatenate(pair_proposals)
            time_idcs = np.concatenate(pair_times)
            agent_polygons = np.asarray(pair_geometries, dtype=object)
            states = self._states[proposal_idcs, time_idcs]

            # get_collision_type's own default, which the call site never overrode. It is not
            # self._config.stopped_speed_threshold, and the two are free to differ.
            is_ego_stopped = (
                np.hypot(states[:, StateIndex.VELOCITY_X], states[:, StateIndex.VELOCITY_Y]) <= 5e-02
            )

            # These two depend on the tracked object alone, so they are per-token constants.
            stopped_by_token, is_agent_by_token = {}, {}
            for token in set(pair_tokens):
                tracked_object = self._observation.unique_objects[token]
                stopped_by_token[token] = is_track_stopped(tracked_object)
                is_agent_by_token[token] = tracked_object.tracked_object_type in AGENT_TYPES
            is_track_stopped_flags = np.array([stopped_by_token[t] for t in pair_tokens])

            centroids = shapely.get_coordinates(shapely.centroid(agent_polygons))
            delta = centroids - states[:, :2]
            unit = delta / np.linalg.norm(delta, axis=-1)[:, None]
            heading = states[:, 2]
            relative_angle = np.arccos(np.cos(heading) * unit[:, 0] + np.sin(heading) * unit[:, 1])
            is_behind = relative_angle > np.deg2rad(150)

            # The front-bumper test is the last `elif`, so it only ran for pairs that reached it.
            # `exterior.coords[0]` and `[3]` are FRONT_LEFT and FRONT_RIGHT of the closed ring; read
            # them back out of GEOS rather than from _ego_coords so they are the polygon's own values.
            hits_front_bumper = np.zeros(n_pairs, dtype=np.bool_)
            reaches_front_test = np.flatnonzero(~is_ego_stopped & ~is_track_stopped_flags & ~is_behind)
            if len(reaches_front_test):
                ring = shapely.get_coordinates(
                    self._ego_polygons[proposal_idcs[reaches_front_test], time_idcs[reaches_front_test]]
                ).reshape(len(reaches_front_test), 5, 2)
                hits_front_bumper[reaches_front_test] = shapely.intersects(
                    creation.linestrings(ring[:, [0, 3]]), agent_polygons[reaches_front_test]
                )

            is_active = ~is_ego_stopped & ~is_track_stopped_flags & ~is_behind
            collisions_at_stopped_track_or_active_front = (~is_ego_stopped & is_track_stopped_flags) | (
                is_active & hits_front_bumper
            )
            collision_at_lateral = is_active & ~hits_front_bumper

            ego_in_multiple_lanes_or_nondrivable_area = (
                self._ego_areas[proposal_idcs, time_idcs, EgoAreaIndex.MULTIPLE_LANES]
                | self._ego_areas[proposal_idcs, time_idcs, EgoAreaIndex.NON_DRIVABLE_AREA]
            )
            is_at_fault = collisions_at_stopped_track_or_active_front | (
                ego_in_multiple_lanes_or_nondrivable_area & collision_at_lateral
            )
            is_red_light = np.array(
                [self._observation.red_light_token in token for token in pair_tokens]
            )

            for pair_idx, token in enumerate(pair_tokens):
                proposal_idx = proposal_idcs[pair_idx]
                if is_red_light[pair_idx] or token in self.proposal_collided_track_ids[proposal_idx]:
                    continue
                if is_at_fault[pair_idx]:
                    no_at_fault_collision_score = 0.0 if is_agent_by_token[token] else 0.5
                    no_collision_scores[proposal_idx] = np.minimum(
                        no_collision_scores[proposal_idx], no_at_fault_collision_score
                    )
                    self._collision_time_idcs[proposal_idx] = min(
                        time_idcs[pair_idx], self._collision_time_idcs[proposal_idx]
                    )
                    self.proposal_fault_collided_track_ids[proposal_idx].append(token)
                else:
                    self.proposal_collided_track_ids[proposal_idx].append(token)

        self._multi_metrics[MultiMetricIndex.NO_COLLISION] = no_collision_scores

    def _calculate_drivable_area_compliance(self) -> None:
        """
        Re-implementation of nuPlan's drivable area compliance metric
        """
        drivable_area_compliance_scores = np.ones(self._num_proposals, dtype=np.float64)
        self.off_road = self._ego_areas[:, :, EgoAreaIndex.NON_DRIVABLE_AREA]
        off_road_mask = self.off_road.any(axis=-1)
        drivable_area_compliance_scores[off_road_mask] = 0.0
        self._multi_metrics[MultiMetricIndex.DRIVABLE_AREA] = drivable_area_compliance_scores

    def _calculate_driving_direction_compliance(self) -> None:
        """
        Re-implementation of nuPlan's driving direction compliance metric
        """
        center_coordinates = self._ego_coords[:, :, BBCoordsIndex.CENTER]
        oncoming_progress = np.zeros(
            (self._num_proposals, self.proposal_sampling.num_poses + 1),
            dtype=np.float64,
        )
        oncoming_progress[:, 1:] = np.linalg.norm(center_coordinates[:, 1:] - center_coordinates[:, :-1], axis=-1)

        # mask out progress along the driving direction
        oncoming_traffic_masks = self._ego_areas[:, :, EgoAreaIndex.ONCOMING_TRAFFIC]
        oncoming_progress[~oncoming_traffic_masks] = 0.0

        # aggregate
        driving_direction_compliance_scores = np.ones(self._num_proposals, dtype=np.float64)
        horizon = int(self._config.driving_direction_horizon / self.proposal_sampling.interval_length)

        oncoming_progress_over_horizon = np.concatenate(
            [
                oncoming_progress[:, max(0, time_idx - horizon): time_idx + 1].sum(axis=-1)[..., None]
                for time_idx in range(oncoming_progress.shape[-1])
            ],
            dtype=np.float64,
            axis=-1,
        )

        for proposal_idx, progress in enumerate(oncoming_progress_over_horizon.max(axis=-1)):
            if progress < self._config.driving_direction_compliance_threshold:
                driving_direction_compliance_scores[proposal_idx] = 1.0
            elif progress < self._config.driving_direction_violation_threshold:
                driving_direction_compliance_scores[proposal_idx] = 0.5
            else:
                driving_direction_compliance_scores[proposal_idx] = 0.0

        self._weighted_metrics[WeightedMetricIndex.DRIVING_DIRECTION] = driving_direction_compliance_scores

    def _calculate_progress(self) -> None:
        """
        Re-implementation of nuPlan's progress metric (non-normalized).
        Calculates progress along the centerline.
        """

        # calculate raw progress in meter
        progress_in_meter = np.zeros(self._num_proposals, dtype=np.float64)
        for proposal_idx in range(self._num_proposals):
            start_point = Point(*self._ego_coords[proposal_idx, 0, BBCoordsIndex.CENTER])
            end_point = Point(*self._ego_coords[proposal_idx, -1, BBCoordsIndex.CENTER])
            progress = self._centerline.project([start_point, end_point])
            progress_in_meter[proposal_idx] = progress[1] - progress[0]

        self._progress_raw = np.clip(progress_in_meter, a_min=0, a_max=None)

    def _calculate_ttc(self):
        """
        Re-implementation of nuPlan's time-to-collision metric.
        """

        ttc_scores = np.ones(self._num_proposals, dtype=np.float64)
        self.temp_collided_track_ids = {
            proposal_idx: copy.deepcopy(self._observation.collided_track_ids)
            for proposal_idx in range(self._num_proposals)
        }
        self.ttc_collided_track_ids = {
            proposal_idx: copy.deepcopy(self._observation.collided_track_ids)
            for proposal_idx in range(self._num_proposals)
        }

        # calculate TTC for 1s in the future with less temporal resolution.
        future_time_idcs = np.arange(0, 10, 3)
        n_future_steps = len(future_time_idcs)

        # create polygons for each ego position and 1s future projection
        coords_exterior = self._ego_coords.copy()
        coords_exterior[:, :, BBCoordsIndex.CENTER, :] = coords_exterior[:, :, BBCoordsIndex.FRONT_LEFT, :]
        coords_exterior_time_steps = np.repeat(coords_exterior[:, :, None], n_future_steps, axis=2)

        speeds = np.hypot(
            self._states[..., StateIndex.VELOCITY_X],
            self._states[..., StateIndex.VELOCITY_Y],
        )

        dxy_per_s = np.stack(
            [
                np.cos(self._states[..., StateIndex.HEADING]) * speeds,
                np.sin(self._states[..., StateIndex.HEADING]) * speeds,
            ],
            axis=-1,
        )

        for idx, future_time_idx in enumerate(future_time_idcs):
            delta_t = float(future_time_idx) * self.proposal_sampling.interval_length
            coords_exterior_time_steps[:, :, idx] = (
                    coords_exterior_time_steps[:, :, idx] + dxy_per_s[:, :, None] * delta_t
            )

        polygons = creation.polygons(coords_exterior_time_steps)

        # Collect every intersecting (proposal, time, agent) triple first, in exactly the order the
        # nested loops used to visit them, then decide all of them with array ops. The per-pair body
        # was 76 of this method's 113 ms -- `is_agent_ahead` alone was 24 ms over 2030 calls, and it
        # is four lines of arithmetic. Only the collided-token state machine below stays a loop,
        # because whether a pair is even evaluated depends on what earlier pairs appended.
        pair_proposals: List[npt.NDArray[np.int64]] = []
        pair_times: List[npt.NDArray[np.int64]] = []
        pair_geometries: List[object] = []
        pair_tokens: List[str] = []

        for time_idx in range(self.proposal_sampling.num_poses + 1):
            for step_idx, future_time_idx in enumerate(future_time_idcs):
                current_time_idx = time_idx + future_time_idx
                occupancy_map = self._observation[current_time_idx]
                intersecting = occupancy_map.query(
                    polygons[:, time_idx, step_idx], predicate="intersects"
                )
                if intersecting.shape[-1] == 0:
                    continue
                pair_proposals.append(intersecting[0])
                pair_times.append(np.full(intersecting.shape[-1], time_idx, dtype=np.int64))
                for geometry_idx in intersecting[1]:
                    pair_geometries.append(occupancy_map._geometries[geometry_idx])
                    pair_tokens.append(occupancy_map.tokens[geometry_idx])

        if pair_tokens:
            proposal_idcs = np.concatenate(pair_proposals)
            time_idcs = np.concatenate(pair_times)

            ego_states = self._states[proposal_idcs, time_idcs, StateIndex.STATE_SE2]
            centroids = shapely.get_coordinates(
                shapely.centroid(np.asarray(pair_geometries, dtype=object))
            )

            # get_agent_relative_angle, vectorized. It reads only the agent's position, never its
            # heading, so the StateSE2 wrappers and the unique_objects heading lookup are dead.
            delta = centroids - ego_states[:, :2]
            unit = delta / np.linalg.norm(delta, axis=-1)[:, None]
            heading = ego_states[:, 2]
            relative_angle = np.arccos(np.cos(heading) * unit[:, 0] + np.sin(heading) * unit[:, 1])
            is_ahead = relative_angle < np.deg2rad(30)
            is_behind = relative_angle > np.deg2rad(150)

            in_multiple_lanes_or_nondrivable_area = (
                self._ego_areas[proposal_idcs, time_idcs, EgoAreaIndex.MULTIPLE_LANES]
                | self._ego_areas[proposal_idcs, time_idcs, EgoAreaIndex.NON_DRIVABLE_AREA]
            )

            # `is_in_layer` is behind a short-circuiting `or`, so it ran ~29 times per sample, not
            # 2030. Evaluating it eagerly would cost 180 ms; restrict it to the same pairs and
            # memoize per (proposal, time), which it is a pure function of.
            in_intersection = np.zeros(len(pair_tokens), dtype=np.bool_)
            intersection_cache: dict = {}
            for pair_idx in np.flatnonzero(~is_ahead & ~in_multiple_lanes_or_nondrivable_area):
                key = (proposal_idcs[pair_idx], time_idcs[pair_idx])
                if key not in intersection_cache:
                    ego_rear_axle = StateSE2(*ego_states[pair_idx])
                    intersection_cache[key] = self._drivable_area_map.is_in_layer(
                        ego_rear_axle.point, layer=SemanticMapLayer.INTERSECTION
                    )
                in_intersection[pair_idx] = intersection_cache[key]

            is_ttc_infraction = is_ahead | (
                (in_multiple_lanes_or_nondrivable_area | in_intersection) & ~is_behind
            )
            is_skipped = np.array(
                [self._observation.red_light_token in token for token in pair_tokens]
            ) | (speeds[proposal_idcs, time_idcs] < self._config.stopped_speed_threshold)

            for pair_idx, token in enumerate(pair_tokens):
                proposal_idx = proposal_idcs[pair_idx]
                if is_skipped[pair_idx] or token in self.temp_collided_track_ids[proposal_idx]:
                    continue
                if is_ttc_infraction[pair_idx]:
                    ttc_scores[proposal_idx] = np.minimum(ttc_scores[proposal_idx], 0.0)
                    self._ttc_time_idcs[proposal_idx] = min(
                        time_idcs[pair_idx], self._ttc_time_idcs[proposal_idx]
                    )
                    self.ttc_collided_track_ids[proposal_idx].append(token)
                else:
                    self.temp_collided_track_ids[proposal_idx].append(token)

        self._weighted_metrics[WeightedMetricIndex.TTC] = ttc_scores

    def _calculate_is_comfortable(self) -> None:
        """
        Re-implementation of nuPlan's comfortability metric.
        """
        time_point_s: npt.NDArray[np.float64] = (
                np.arange(0, self.proposal_sampling.num_poses + 1).astype(np.float64)
                * self.proposal_sampling.interval_length
        )
        self.is_comfortable = ego_is_comfortable(self._states, time_point_s)
        # print(is_comfortable)
        self._weighted_metrics[WeightedMetricIndex.COMFORTABLE] = np.all(self.is_comfortable, axis=-1)
import torch

from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
import lzma
import os
import pickle
import time
from pathlib import Path
from navsim.evaluate.pdm_score import transform_trajectories_as_array
from navsim.common.dataclasses import Trajectory
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import (
    MultiMetricIndex,
    WeightedMetricIndex,
)
import numpy as np

# metric_cache_loader = MetricCacheLoader(Path(os.getenv("NAVSIM_EXP_ROOT") + "/metric_cache"))
proposal_sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
simulator = PDMSimulator(proposal_sampling)
config = PDMScorerConfig( )
scorer = PDMScorer(proposal_sampling, config)

def get_scores(args):

    return [get_sub_score(a["token"],a["poses"],a["test"]) for a in args]


# Standalone profiling put a sample at 500 ms (lzma 35 / transform 119 / simulate 78 / score 268),
# but training implies ~800 ms. That benchmark re-read the same 6 metric caches, so its lzma phase
# was served from page cache while training touches a different token every step over JuiceFS.
# These timers run inside the Ray worker, which has no route to the driver's log (log_to_driver is
# False), so each worker appends to its own file for tools/parse_score_phases.py.
_PHASE_LOG = None


def _phase_log_handle():
    global _PHASE_LOG
    if _PHASE_LOG is None:
        directory = Path(os.getenv("CHAINFLOW_SCORE_PHASE_LOG", "/tmp/navsim_score_phases"))
        directory.mkdir(parents=True, exist_ok=True)
        _PHASE_LOG = open(directory / f"{os.getpid()}.csv", "a", buffering=1)
    return _PHASE_LOG


def _log_ttc_fallback(exc: BaseException) -> None:
    """Records a TTC = 2.0 fallback. Its own file so tools/parse_score_phases.py keeps parsing."""
    if not os.getenv("CHAINFLOW_SCORE_PHASE_TIMING"):
        return
    directory = Path(os.getenv("CHAINFLOW_SCORE_PHASE_LOG", "/tmp/navsim_score_phases"))
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / f"ttc_fallback_{os.getpid()}.csv", "a", buffering=1) as handle:
        handle.write(f"{type(exc).__name__},{str(exc)[:120]!r}\n")


def get_sub_score( metric_cache,poses,test):
    phases = {} if os.getenv("CHAINFLOW_SCORE_PHASE_TIMING") else None
    if phases is not None:
        clock = time.perf_counter()

    with lzma.open(metric_cache, "rb") as f:
        metric_cache = pickle.load(f)

    if phases is not None:
        phases["lzma"] = time.perf_counter() - clock
        clock = time.perf_counter()

    initial_ego_state = metric_cache.ego_state

    # Trajectory only for its default sampling and its shape assertion; the call below is a batched,
    # bit-identical replacement for the per-proposal transform_trajectory loop.
    trajectory_states = transform_trajectories_as_array(
        np.asarray(poses),
        initial_ego_state,
        Trajectory(np.asarray(poses[0])).trajectory_sampling,
        simulator.proposal_sampling,
    )

    if phases is not None:
        phases["transform"] = time.perf_counter() - clock
        clock = time.perf_counter()

    simulated_states = simulator.simulate_proposals(trajectory_states, initial_ego_state)#32,41,11

    if phases is not None:
        phases["simulate"] = time.perf_counter() - clock
        clock = time.perf_counter()

    final_scores=scorer.score_proposals(
        simulated_states,
        metric_cache.observation,
        metric_cache.centerline,
        metric_cache.route_lane_ids,
        metric_cache.drivable_area_map,
        metric_cache.pdm_progress
    )

    if phases is not None:
        phases["score"] = time.perf_counter() - clock
        _phase_log_handle().write(
            "{lzma:.4f},{transform:.4f},{simulate:.4f},{score:.4f},{n}\n".format(n=len(poses), **phases)
        )

    num_col=2

    key_agent_corners = np.zeros([len(final_scores), scorer.proposal_sampling.num_poses ,num_col, 4, 2])
    key_agent_labels = np.zeros([len(final_scores), scorer.proposal_sampling.num_poses ,num_col],dtype=bool)
    ego_areas = scorer._ego_areas[:,1:,1:]

    no_at_fault_collisions = scorer._multi_metrics[MultiMetricIndex.NO_COLLISION, :]
    drivable_area_compliance = scorer._multi_metrics[MultiMetricIndex.DRIVABLE_AREA, :]
    driving_direction_compliance = scorer._weighted_metrics[WeightedMetricIndex.DRIVING_DIRECTION, :  ]

    ego_progress = scorer._weighted_metrics[WeightedMetricIndex.PROGRESS, :]
    time_to_collision_within_bound = scorer._weighted_metrics[WeightedMetricIndex.TTC, :]
    comfort = scorer._weighted_metrics[WeightedMetricIndex.COMFORTABLE, :]


    scores=np.stack([no_at_fault_collisions,drivable_area_compliance,
                     ego_progress,time_to_collision_within_bound,comfort, driving_direction_compliance, final_scores
                     ],axis=-1)#[:,None]

    if not test:
        for i in range(len(scores)):
            # proposal_collided_track_ids=scorer.proposal_collided_track_ids[i]
            proposal_fault_collided_track_ids = scorer.proposal_fault_collided_track_ids[i]
            # temp_collided_track_ids=scorer.temp_collided_track_ids[i]

            if len(proposal_fault_collided_track_ids):
                col_token=proposal_fault_collided_track_ids[0]
                collision_time_idcs = int(scorer._collision_time_idcs[i])+1

                for time_idx in range(1,collision_time_idcs):
                    if  col_token in scorer._observation[time_idx].tokens:
                        key_agent_labels[i][time_idx-1,0] = True
                        key_agent_corners[i][time_idx-1,0]=np.array(scorer._observation[time_idx][col_token].boundary.xy).T[:4]

            ttc_collided_track_ids = scorer.ttc_collided_track_ids[i]

            if len(ttc_collided_track_ids):
                ttc_token=ttc_collided_track_ids[0]
                ttc_time_idcs = int(scorer._ttc_time_idcs[i])+1

                for time_idx in range(1,ttc_time_idcs):
                    if  ttc_token in scorer._observation[time_idx].tokens:
                        key_agent_labels[i][time_idx-1,1] = True
                        key_agent_corners[i][time_idx-1,1]=np.array(scorer._observation[time_idx][ttc_token].boundary.xy).T[:4]

        theta = initial_ego_state.rear_axle.heading
        origin_x = initial_ego_state.rear_axle.x
        origin_y = initial_ego_state.rear_axle.y

        c, s = np.cos(theta), np.sin(theta)
        mat = np.array([[c, -s],
                        [s, c]])

        key_agent_corners[...,0]-=origin_x
        key_agent_corners[...,1]-=origin_y

        key_agent_corners=key_agent_corners.dot(mat)

    return scores,key_agent_corners,key_agent_labels,ego_areas


def get_score_inputs(args):
    """CPU half of the torch backend: everything up to, but not including, the geometry.

    ``simulate`` stays here on purpose. Its cost is real (116 ms of the 329 ms sample) but
    ``batch_lqr_utils`` leans on ``np.linalg.pinv``, and LAPACK and cuSOLVER do not agree bit for
    bit; 40 Euler steps amplify that. So the Ray fan-out is still what parallelizes it, and only the
    geometry moves to the device.

    Returns dense arrays only -- unlike the decoded metric cache, whose STRtrees and Polygons cost
    42 ms a sample to re-serialize. ``progress`` and ``comfort`` are computed here too: they are
    shapely and scipy calls that never reach the device, so leaving them next to the geometry would
    put them in the driver's serial per-sample loop instead of in parallel across samples.
    """
    from navsim.agents.chainflow_vla.utils.pdm_score_bundle import build_score_bundle_arrays
    from navsim.agents.chainflow_vla.utils.pdm_score_torch import PDMScorerTorch

    scorer = PDMScorerTorch(simulator.proposal_sampling)
    outputs = []
    for arg in args:
        phases = {} if os.getenv("CHAINFLOW_SCORE_PHASE_TIMING") else None
        if phases is not None:
            clock = time.perf_counter()

        with lzma.open(arg["token"], "rb") as handle:
            metric_cache = pickle.load(handle)

        if phases is not None:
            phases["lzma"] = time.perf_counter() - clock
            clock = time.perf_counter()

        poses = np.asarray(arg["poses"])
        trajectory_states = transform_trajectories_as_array(
            poses,
            metric_cache.ego_state,
            Trajectory(np.asarray(poses[0])).trajectory_sampling,
            simulator.proposal_sampling,
        )

        if phases is not None:
            phases["transform"] = time.perf_counter() - clock
            clock = time.perf_counter()

        simulated_states = simulator.simulate_proposals(trajectory_states, metric_cache.ego_state)

        if phases is not None:
            phases["simulate"] = time.perf_counter() - clock
            clock = time.perf_counter()

        arrays = build_score_bundle_arrays(metric_cache)
        centerline = getattr(metric_cache.centerline, "linestring", metric_cache.centerline)
        host = scorer.host_metrics(simulated_states, centerline)

        if phases is not None:
            # Written into the "score" column so tools/parse_score_phases.py keeps parsing, but on
            # this path it is the bundle build plus the two host-side metrics -- the geometry itself
            # happens on the device.
            phases["score"] = time.perf_counter() - clock
            _phase_log_handle().write(
                "{lzma:.4f},{transform:.4f},{simulate:.4f},{score:.4f},{n}\n".format(
                    n=len(poses), **phases
                )
            )

        outputs.append((simulated_states, arrays, host))
    return outputs
