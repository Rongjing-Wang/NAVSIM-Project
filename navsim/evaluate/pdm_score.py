import numpy as np
import numpy.typing as npt

from typing import Any, Dict, List, Tuple

from nuplan.common.actor_state.state_representation import StateSE2, TimePoint
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.geometry.convert import matrix_from_pose, relative_to_absolute_poses
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
from nuplan.planning.simulation.planner.ml_planner.transform_utils import (
    _get_fixed_timesteps,
    _se2_vel_acc_to_ego_state,
)

from navsim.common.dataclasses import PDMResults, Trajectory
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import ego_states_to_state_array
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import (
    EgoAreaIndex,
    MultiMetricIndex,
    StateIndex,
    WeightedMetricIndex,
)
from navsim.planning.metric_caching.metric_cache import MetricCache


def transform_trajectory(pred_trajectory: Trajectory, initial_ego_state: EgoState) -> InterpolatedTrajectory:
    """
    Transform trajectory in global frame and return as InterpolatedTrajectory
    :param pred_trajectory: trajectory dataclass in ego frame
    :param initial_ego_state: nuPlan's ego state object
    :return: nuPlan's InterpolatedTrajectory
    """

    future_sampling = pred_trajectory.trajectory_sampling
    timesteps = _get_fixed_timesteps(initial_ego_state, future_sampling.time_horizon, future_sampling.interval_length)

    relative_poses = np.array(pred_trajectory.poses, dtype=np.float64)
    relative_states = [StateSE2.deserialize(pose) for pose in relative_poses]
    absolute_states = relative_to_absolute_poses(initial_ego_state.rear_axle, relative_states)

    # NOTE: velocity and acceleration ignored by LQR + bicycle model
    agent_states = [
        _se2_vel_acc_to_ego_state(
            state,
            [0.0, 0.0],
            [0.0, 0.0],
            timestep,
            initial_ego_state.car_footprint.vehicle_parameters,
        )
        for state, timestep in zip(absolute_states, timesteps)
    ]

    # NOTE: maybe make addition of initial_ego_state optional
    return InterpolatedTrajectory([initial_ego_state] + agent_states)


def get_trajectory_as_array(
    trajectory: InterpolatedTrajectory,
    future_sampling: TrajectorySampling,
    start_time: TimePoint,
) -> npt.NDArray[np.float64]:
    """
    Interpolated trajectory and return as numpy array
    :param trajectory: nuPlan's InterpolatedTrajectory object
    :param future_sampling: Sampling parameters for interpolation
    :param start_time: TimePoint object of start
    :return: Array of interpolated trajectory states.
    """

    times_s = np.arange(
        0.0,
        future_sampling.time_horizon + future_sampling.interval_length,
        future_sampling.interval_length,
    )
    times_s += start_time.time_s
    times_us = [int(time_s * 1e6) for time_s in times_s]
    times_us = np.clip(times_us, trajectory.start_time.time_us, trajectory.end_time.time_us)
    time_points = [TimePoint(time_us) for time_us in times_us]

    trajectory_ego_states: List[EgoState] = trajectory.get_state_at_times(time_points)

    return ego_states_to_state_array(trajectory_ego_states)


def transform_trajectories_as_array(
    poses: npt.NDArray[np.float32],
    initial_ego_state: EgoState,
    future_sampling: TrajectorySampling,
    proposal_sampling: TrajectorySampling,
) -> npt.NDArray[np.float64]:
    """
    Batched equivalent of transform_trajectory + get_trajectory_as_array over the proposal axis.

    The per-proposal path spends 104 of its 133 ms/sample building 2624 EgoState objects (one per
    interpolated pose) and reading them straight back out into an array, for a result whose only
    consumer -- BatchLQRTracker -- reads X/Y/HEADING and nothing else (batch_lqr.py:218-220,251).
    Since the knot times and the query times are the same for every proposal, the interpolation
    reduces to one set of shared weights applied along a batch axis.

    This reproduces the original arithmetic operation for operation, including two things that look
    like they could be skipped but are observable: the rear-axle -> center -> rear-axle round trip
    inside CarFootprint (which perturbs x/y by an ulp of the global coordinate), and scipy's
    interp1d slope form. Bit-exactness is asserted by tools/check_transform_equivalence.py.

    :param poses: (n_proposals, n_poses, 3) trajectories in ego frame
    :param initial_ego_state: nuPlan's ego state object
    :param future_sampling: sampling of `poses`
    :param proposal_sampling: sampling to interpolate onto
    :return: (n_proposals, proposal_sampling.num_poses + 1, StateIndex.size()) array
    """
    n_proposals, n_poses = poses.shape[0], poses.shape[1]
    timesteps = _get_fixed_timesteps(initial_ego_state, future_sampling.time_horizon, future_sampling.interval_length)

    origin = initial_ego_state.rear_axle
    # CarFootprint stores the center and derives the rear axle back from it, so every pose that goes
    # through an EgoState comes out as (x + d*cos) - d*cos rather than x.
    rear_axle_to_center = initial_ego_state.car_footprint.rear_axle_to_center_dist

    # relative_to_absolute_poses: origin_transform @ per-pose transform, flattened over proposals.
    relative_poses = np.asarray(poses, dtype=np.float64).reshape(-1, 3)
    cos_relative, sin_relative = np.cos(relative_poses[:, 2]), np.sin(relative_poses[:, 2])
    relative_transforms = np.zeros((len(relative_poses), 3, 3), dtype=np.float64)
    relative_transforms[:, 0, 0] = cos_relative
    relative_transforms[:, 0, 1] = -sin_relative
    relative_transforms[:, 0, 2] = relative_poses[:, 0]
    relative_transforms[:, 1, 0] = sin_relative
    relative_transforms[:, 1, 1] = cos_relative
    relative_transforms[:, 1, 2] = relative_poses[:, 1]
    relative_transforms[:, 2, 2] = 1.0

    absolute_transforms = matrix_from_pose(origin) @ relative_transforms
    absolute_headings = np.arctan2(absolute_transforms[:, 1, 0], absolute_transforms[:, 0, 0])
    cos_absolute, sin_absolute = np.cos(absolute_headings), np.sin(absolute_headings)

    knot_times = np.empty(n_poses + 1, dtype=np.int64)
    knot_times[0] = initial_ego_state.time_point.time_us
    knot_times[1:] = [int(timestep * 1e6) for timestep in timesteps]

    # InterpolatedTrajectory splits each state into 8 linear channels and 1 angular channel; the
    # velocity/acceleration/steering channels of the predicted poses are all zero by construction.
    linear_knots = np.zeros((n_proposals, n_poses + 1, 8), dtype=np.float64)
    linear_knots[:, :, 0] = knot_times
    linear_knots[:, 0, 1] = origin.x
    linear_knots[:, 0, 2] = origin.y
    linear_knots[:, 0, 3] = initial_ego_state.dynamic_car_state.rear_axle_velocity_2d.x
    linear_knots[:, 0, 4] = initial_ego_state.dynamic_car_state.rear_axle_velocity_2d.y
    linear_knots[:, 0, 5] = initial_ego_state.dynamic_car_state.rear_axle_acceleration_2d.x
    linear_knots[:, 0, 6] = initial_ego_state.dynamic_car_state.rear_axle_acceleration_2d.y
    linear_knots[:, 0, 7] = initial_ego_state.tire_steering_angle
    linear_knots[:, 1:, 1] = (
        (absolute_transforms[:, 0, 2] + rear_axle_to_center * cos_absolute) - rear_axle_to_center * cos_absolute
    ).reshape(n_proposals, n_poses)
    linear_knots[:, 1:, 2] = (
        (absolute_transforms[:, 1, 2] + rear_axle_to_center * sin_absolute) - rear_axle_to_center * sin_absolute
    ).reshape(n_proposals, n_poses)

    angular_knots = np.empty((n_proposals, n_poses + 1), dtype=np.float64)
    angular_knots[:, 0] = origin.heading
    angular_knots[:, 1:] = absolute_headings.reshape(n_proposals, n_poses)
    angular_knots = np.unwrap(angular_knots, axis=-1)

    times_s = np.arange(
        0.0,
        proposal_sampling.time_horizon + proposal_sampling.interval_length,
        proposal_sampling.interval_length,
    )
    times_s += initial_ego_state.time_point.time_s
    times_us = np.clip([int(time_s * 1e6) for time_s in times_s], knot_times[0], knot_times[-1])

    # scipy's interp1d._call_linear, whose lo/hi/slope are shared by every proposal.
    hi = np.searchsorted(knot_times, times_us).clip(1, n_poses)
    lo = hi - 1
    intervals = (knot_times[hi] - knot_times[lo])[None, :, None]
    offsets = (times_us - knot_times[lo])[None, :, None]

    linear_states = (linear_knots[:, hi] - linear_knots[:, lo]) / intervals * offsets + linear_knots[:, lo]
    angular_states = (angular_knots[:, hi] - angular_knots[:, lo]) / intervals[..., 0] * offsets[
        ..., 0
    ] + angular_knots[:, lo]
    headings = (angular_states - -np.pi) % (2 * np.pi) + -np.pi
    cos_headings, sin_headings = np.cos(headings), np.sin(headings)

    states = np.zeros((n_proposals, len(times_us), StateIndex.size()), dtype=np.float64)
    states[..., StateIndex.X] = (
        linear_states[..., 1] + rear_axle_to_center * cos_headings
    ) - rear_axle_to_center * cos_headings
    states[..., StateIndex.Y] = (
        linear_states[..., 2] + rear_axle_to_center * sin_headings
    ) - rear_axle_to_center * sin_headings
    states[..., StateIndex.HEADING] = headings
    states[..., StateIndex.VELOCITY_2D] = linear_states[..., 3:5]
    states[..., StateIndex.ACCELERATION_2D] = linear_states[..., 5:7]
    states[..., StateIndex.STEERING_ANGLE] = linear_states[..., 7]
    return states


def pdm_score(
    metric_cache: MetricCache,
    model_trajectory: Trajectory,
    future_sampling: TrajectorySampling,
    simulator: PDMSimulator,
    scorer: PDMScorer,
) -> PDMResults:
    """
    Runs PDM-Score and saves results in dataclass.
    :param metric_cache: Metric cache dataclass
    :param model_trajectory: Predicted trajectory in ego frame.
    :return: Dataclass of PDM-Subscores.
    """

    initial_ego_state = metric_cache.ego_state

    pdm_trajectory = metric_cache.trajectory
    pred_trajectory = transform_trajectory(model_trajectory, initial_ego_state)

    pdm_states, pred_states = (
        get_trajectory_as_array(pdm_trajectory, future_sampling, initial_ego_state.time_point),
        get_trajectory_as_array(pred_trajectory, future_sampling, initial_ego_state.time_point),
    )

    trajectory_states = np.concatenate([pdm_states[None, ...], pred_states[None, ...]], axis=0)

    simulated_states = simulator.simulate_proposals(trajectory_states, initial_ego_state)

    scores = scorer.score_proposals(
        simulated_states,
        metric_cache.observation,
        metric_cache.centerline,
        metric_cache.route_lane_ids,
        metric_cache.drivable_area_map,
    )

    # TODO: Refactor & add / modify existing metrics.
    pred_idx = 1

    no_at_fault_collisions = scorer._multi_metrics[MultiMetricIndex.NO_COLLISION, pred_idx]
    drivable_area_compliance = scorer._multi_metrics[MultiMetricIndex.DRIVABLE_AREA, pred_idx]

    ego_progress = scorer._weighted_metrics[WeightedMetricIndex.PROGRESS, pred_idx]
    time_to_collision_within_bound = scorer._weighted_metrics[WeightedMetricIndex.TTC, pred_idx]
    comfort = scorer._weighted_metrics[WeightedMetricIndex.COMFORTABLE, pred_idx]
    driving_direction_compliance = scorer._weighted_metrics[WeightedMetricIndex.DRIVING_DIRECTION, pred_idx]

    score = scores[pred_idx]

    return PDMResults(
        no_at_fault_collisions,
        drivable_area_compliance,
        ego_progress,
        time_to_collision_within_bound,
        comfort,
        driving_direction_compliance,
        score,
    )


def pdm_score_all_proposals(
    metric_cache: MetricCache,
    proposals: npt.NDArray[np.float64],
    future_sampling: TrajectorySampling,
    simulator: PDMSimulator,
    scorer: PDMScorer,
) -> List[PDMResults]:
    """
    Score every proposal with the official metric using a single simulate + score pass.
    :param metric_cache: Metric cache dataclass
    :param proposals: Candidate trajectories in ego frame, shape [num_proposals, num_poses, 3]
    :return: One PDMResults per proposal, in proposal order.
    """

    # Proposals are coupled only through max_raw_progress in PDMScorer._aggregate_scores, so the
    # aggregation is redone per proposal against the two-row batch pdm_score() would have used.
    # Every value therefore matches calling pdm_score() once per proposal.
    initial_ego_state = metric_cache.ego_state
    num_proposals = len(proposals)

    trajectory_states = np.stack(
        [get_trajectory_as_array(metric_cache.trajectory, future_sampling, initial_ego_state.time_point)]
        + [
            get_trajectory_as_array(
                transform_trajectory(Trajectory(poses), initial_ego_state),
                future_sampling,
                initial_ego_state.time_point,
            )
            for poses in proposals
        ],
        axis=0,
    )

    simulated_states = simulator.simulate_proposals(trajectory_states, initial_ego_state)
    scorer.score_proposals(
        simulated_states,
        metric_cache.observation,
        metric_cache.centerline,
        metric_cache.route_lane_ids,
        metric_cache.drivable_area_map,
    )

    weights = scorer._config.weighted_metrics_array
    multiplicative = scorer._multi_metrics.prod(axis=0)
    raw_progress = scorer._progress_raw * multiplicative

    results: List[PDMResults] = []
    for proposal_idx in range(num_proposals):
        pair = [0, proposal_idx + 1]
        pair_multiplicative = multiplicative[pair]
        pair_raw_progress = raw_progress[pair]

        max_raw_progress = np.max(pair_raw_progress)
        if max_raw_progress > scorer._config.progress_distance_threshold:
            normalized_progress = pair_raw_progress / max_raw_progress
        else:
            normalized_progress = np.ones(2, dtype=np.float64)
            normalized_progress[pair_multiplicative == 0.0] = 0.0

        pair_weighted = scorer._weighted_metrics[:, pair].copy()
        pair_weighted[WeightedMetricIndex.PROGRESS] = normalized_progress
        weighted_score = (pair_weighted * weights[..., None]).sum(axis=0) / weights.sum()

        results.append(
            PDMResults(
                float(scorer._multi_metrics[MultiMetricIndex.NO_COLLISION, proposal_idx + 1]),
                float(scorer._multi_metrics[MultiMetricIndex.DRIVABLE_AREA, proposal_idx + 1]),
                float(normalized_progress[1]),
                float(scorer._weighted_metrics[WeightedMetricIndex.TTC, proposal_idx + 1]),
                float(scorer._weighted_metrics[WeightedMetricIndex.COMFORTABLE, proposal_idx + 1]),
                float(scorer._weighted_metrics[WeightedMetricIndex.DRIVING_DIRECTION, proposal_idx + 1]),
                float(pair_multiplicative[1] * weighted_score[1]),
            )
        )

    return results


def pdm_score_with_details(
    metric_cache: MetricCache,
    model_trajectory: Trajectory,
    future_sampling: TrajectorySampling,
    simulator: PDMSimulator,
    scorer: PDMScorer,
) -> Tuple[PDMResults, Dict[str, Any]]:
    """
    Same as :func:`pdm_score`, but also returns intermediate arrays and scorer
    internals needed by InternVL per-token evaluation artifacts.
    """

    initial_ego_state = metric_cache.ego_state

    pdm_trajectory = metric_cache.trajectory
    pred_trajectory = transform_trajectory(model_trajectory, initial_ego_state)

    pdm_states, pred_states = (
        get_trajectory_as_array(pdm_trajectory, future_sampling, initial_ego_state.time_point),
        get_trajectory_as_array(pred_trajectory, future_sampling, initial_ego_state.time_point),
    )

    trajectory_states = np.concatenate([pdm_states[None, ...], pred_states[None, ...]], axis=0)

    simulated_states = simulator.simulate_proposals(trajectory_states, initial_ego_state)

    scores = scorer.score_proposals(
        simulated_states,
        metric_cache.observation,
        metric_cache.centerline,
        metric_cache.route_lane_ids,
        metric_cache.drivable_area_map,
    )

    pred_idx = 1

    no_at_fault_collisions = scorer._multi_metrics[MultiMetricIndex.NO_COLLISION, pred_idx]
    drivable_area_compliance = scorer._multi_metrics[MultiMetricIndex.DRIVABLE_AREA, pred_idx]

    ego_progress = scorer._weighted_metrics[WeightedMetricIndex.PROGRESS, pred_idx]
    time_to_collision_within_bound = scorer._weighted_metrics[WeightedMetricIndex.TTC, pred_idx]
    comfort = scorer._weighted_metrics[WeightedMetricIndex.COMFORTABLE, pred_idx]
    driving_direction_compliance = scorer._weighted_metrics[WeightedMetricIndex.DRIVING_DIRECTION, pred_idx]

    score = scores[pred_idx]

    results = PDMResults(
        no_at_fault_collisions,
        drivable_area_compliance,
        ego_progress,
        time_to_collision_within_bound,
        comfort,
        driving_direction_compliance,
        score,
    )

    details: Dict[str, Any] = {
        "pred_idx": pred_idx,
        "pdm_states": pdm_states,
        "pred_states": pred_states,
        "simulated_states_pred": simulated_states[pred_idx],
        "score": float(score),
        "no_at_fault_collisions": float(no_at_fault_collisions),
        "drivable_area_compliance": float(drivable_area_compliance),
        "ego_progress": float(ego_progress),
        "time_to_collision_within_bound": float(time_to_collision_within_bound),
        "comfort": float(comfort),
        "driving_direction_compliance": float(driving_direction_compliance),
        "progress_raw_m": float(scorer._progress_raw[pred_idx]),
        "ego_area_multiple_lanes": scorer._ego_areas[pred_idx, :, EgoAreaIndex.MULTIPLE_LANES].tolist(),
        "ego_area_non_drivable_area": scorer._ego_areas[pred_idx, :, EgoAreaIndex.NON_DRIVABLE_AREA].tolist(),
        "ego_area_oncoming_traffic": scorer._ego_areas[pred_idx, :, EgoAreaIndex.ONCOMING_TRAFFIC].tolist(),
        "collision_time_idx": float(scorer._collision_time_idcs[pred_idx]),
        "ttc_time_idx": float(scorer._ttc_time_idcs[pred_idx]),
    }

    return results, details
