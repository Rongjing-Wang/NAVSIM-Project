"""EPDMS (NAVSIM v2) scoring on top of the existing v1 metric cache.

The v1 ``MetricCache`` has 7 fields; v2's has 16. Rather than rebuild the cache,
the two fields the v2 scorer actually needs -- the human's past trajectory (for
HISTORY_COMFORT) and the human's future trajectory (for ``human_penalty_filter``)
-- are reconstructed from the ``Scene``, which the evaluation already loads. The
remaining v2 inputs (observation with red-light polygons, centerline, route lane
ids, drivable area map) are all present in the v1 cache.
"""

from typing import List, Tuple

import numpy as np
import numpy.typing as npt
import pandas as pd
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.vehicle_parameters import VehicleParameters, get_pacifica_parameters
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

from navsim.common.dataclasses import NAVSIM_INTERVAL_LENGTH, Scene, Trajectory
from navsim.evaluate.pdm_score import get_trajectory_as_array, transform_trajectory
from navsim.planning.metric_caching.metric_cache import MetricCache
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer_v2 import PDMScorerV2
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator

# navsim_scenario.sample_past_indices(TrajectorySampling(num_poses=3, interval_length=0.5), 0, 1.5, None)
PAST_FRAME_OFFSETS: List[int] = [-3, -2, -1, 0]


def build_past_human_trajectory(
    scene: Scene, vehicle_parameters: VehicleParameters = get_pacifica_parameters()
) -> InterpolatedTrajectory:
    """
    Rebuilds ``MetricCache.past_human_trajectory`` from the scene's history frames.
    :param scene: scene dataclass holding the history frames
    :param vehicle_parameters: extent of the ego vehicle
    :return: 1.5s of human ego states at 2Hz, ending at the current frame
    """
    initial_frame_idx = scene.scene_metadata.num_history_frames - 1

    ego_states: List[EgoState] = []
    for offset in PAST_FRAME_OFFSETS:
        frame = scene.frames[initial_frame_idx + offset]
        ego_states.append(
            EgoState.build_from_rear_axle(
                StateSE2(*frame.ego_status.ego_pose),
                tire_steering_angle=0.0,
                vehicle_parameters=vehicle_parameters,
                time_point=TimePoint(int(frame.timestamp)),
                rear_axle_velocity_2d=StateVector2D(*frame.ego_status.ego_velocity),
                rear_axle_acceleration_2d=StateVector2D(*frame.ego_status.ego_acceleration),
            )
        )

    return InterpolatedTrajectory(ego_states)


def build_human_trajectory(scene: Scene, proposal_sampling: TrajectorySampling) -> Trajectory:
    """
    Rebuilds ``MetricCache.human_trajectory`` from the scene's future frames.
    :param scene: scene dataclass holding the future frames
    :param proposal_sampling: sampling of the scored horizon
    :return: human future trajectory in ego frame
    """
    num_trajectory_frames = int(round(proposal_sampling.time_horizon / NAVSIM_INTERVAL_LENGTH))
    return scene.get_future_trajectory(num_trajectory_frames=num_trajectory_frames)


def epdms_score(
    metric_cache: MetricCache,
    model_trajectory: Trajectory,
    scene: Scene,
    future_sampling: TrajectorySampling,
    simulator: PDMSimulator,
    scorer: PDMScorerV2,
) -> Tuple[pd.DataFrame, npt.NDArray[np.float64]]:
    """
    Runs the EPDMS sub-metrics for one token.
    :param metric_cache: v1 metric cache of the sample
    :param model_trajectory: predicted trajectory in ego frame
    :param scene: scene of the same token, used for the human trajectories
    :param future_sampling: sampling configuration of the scored horizon
    :param simulator: LQR + bicycle simulator applied to the trajectory
    :param scorer: EPDMS scorer
    :return: single-row dataframe of sub-scores, and the simulated ego states
    """
    initial_ego_state = metric_cache.ego_state

    pdm_states = get_trajectory_as_array(metric_cache.trajectory, future_sampling, initial_ego_state.time_point)
    pred_trajectory = transform_trajectory(model_trajectory, initial_ego_state)
    pred_states = get_trajectory_as_array(pred_trajectory, future_sampling, initial_ego_state.time_point)

    trajectory_states = np.concatenate([pdm_states[None, ...], pred_states[None, ...]], axis=0)
    simulated_states = simulator.simulate_proposals(trajectory_states, initial_ego_state)

    past_human_trajectory = build_past_human_trajectory(scene)

    pred_idx = 1
    pdm_result = scorer.score_proposals(
        simulated_states,
        metric_cache.observation,
        metric_cache.centerline,
        metric_cache.route_lane_ids,
        metric_cache.drivable_area_map,
        human_past_trajectory=past_human_trajectory,
    )[pred_idx]

    if scorer._config.human_penalty_filter:
        _apply_human_penalty_filter(
            pdm_result=pdm_result,
            metric_cache=metric_cache,
            scene=scene,
            future_sampling=future_sampling,
            simulator=simulator,
            scorer=scorer,
        )

    return pdm_result, simulated_states[pred_idx]


def _apply_human_penalty_filter(
    pdm_result: pd.DataFrame,
    metric_cache: MetricCache,
    scene: Scene,
    future_sampling: TrajectorySampling,
    simulator: PDMSimulator,
    scorer: PDMScorerV2,
) -> None:
    """
    Waives any sub-metric the human driver also fails, in place. NAVSIM v2 only.

    Note this only rewrites the reported sub-metric columns; ``multiplicative_metrics_prod``
    and ``weighted_metrics`` are left as scored, so ``compute_final_scores`` is unaffected.
    This matches the reference v2 implementation.
    """
    initial_ego_state = metric_cache.ego_state

    human_trajectory = transform_trajectory(
        build_human_trajectory(scene, scorer.proposal_sampling), initial_ego_state
    )
    human_states = get_trajectory_as_array(human_trajectory, future_sampling, initial_ego_state.time_point)
    human_simulated_states = simulator.simulate_proposals(human_states[None, ...], initial_ego_state)

    human_result = scorer.score_proposals(
        human_simulated_states,
        metric_cache.observation,
        metric_cache.centerline,
        metric_cache.route_lane_ids,
        metric_cache.drivable_area_map,
    )[0]

    for column in human_result.columns:
        if column in ["multiplicative_metrics_prod", "weighted_metrics", "weighted_metrics_array"]:
            continue
        if human_result[column].iloc[0] == 0:
            pdm_result.at[0, column] = 1


def compute_final_scores(pdm_score_df: pd.DataFrame, two_frame_index: int) -> pd.DataFrame:
    """
    Folds two-frame extended comfort into the weighted average and computes EPDMS.

    A NaN TFEC (token with no adjacent frame) zeroes both the metric and its weight,
    so the denominator drops from 16 to 14 for that token instead of scoring it 0.
    :param pdm_score_df: dataframe of per-token sub-scores
    :param two_frame_index: index of TFEC inside the weighted metric arrays
    :return: dataframe with a ``score`` column
    """
    df = pdm_score_df.copy()

    two_frame_scores = df["two_frame_extended_comfort"].to_numpy()
    weighted_metrics = np.stack(df["weighted_metrics"].to_numpy())
    weighted_metrics_array = np.stack(df["weighted_metrics_array"].to_numpy())

    mask = np.isnan(two_frame_scores)
    weighted_metrics[mask, two_frame_index] = 0.0
    weighted_metrics_array[mask, two_frame_index] = 0.0
    weighted_metrics[~mask, two_frame_index] = two_frame_scores[~mask]

    weighted_sum = (weighted_metrics * weighted_metrics_array).sum(axis=1)
    total_weight = weighted_metrics_array.sum(axis=1)
    total_weight[total_weight == 0.0] = np.nan

    df["score"] = df["multiplicative_metrics_prod"].to_numpy() * (weighted_sum / total_weight)
    df.drop(columns=["weighted_metrics", "weighted_metrics_array", "multiplicative_metrics_prod"], inplace=True)

    return df


def infer_adjacent_mapping(score_df: pd.DataFrame, time_gap_threshold: float = 0.55) -> dict:
    """
    Pairs each token with the temporally preceding token of the same log.
    :param score_df: dataframe with ``token``, ``log_name`` and ``start_time`` columns
    :param time_gap_threshold: maximum gap [s] for two frames to count as adjacent
    :return: mapping of current token to previous token
    """
    adjacent_mapping = {}

    for _, group_df in score_df.groupby("log_name"):
        group_df = group_df.sort_values(by="start_time").reset_index(drop=True)
        for i in range(1, len(group_df)):
            time_diff = group_df.iloc[i]["start_time"] - group_df.iloc[i - 1]["start_time"]
            if abs(time_diff) <= time_gap_threshold:
                adjacent_mapping[group_df.iloc[i]["token"]] = group_df.iloc[i - 1]["token"]

    return adjacent_mapping


def aggregate_two_frame_comfort(
    score_df: pd.DataFrame,
    adjacent_mapping: dict,
    proposal_sampling: TrajectorySampling,
) -> pd.DataFrame:
    """
    Fills the ``two_frame_extended_comfort`` column from adjacent token pairs.
    :param score_df: per-token dataframe carrying ``ego_simulated_states`` and ``start_time``
    :param adjacent_mapping: mapping of current token to previous token
    :param proposal_sampling: sampling of the scored horizon
    :return: dataframe indexed by token with TFEC filled where a pair exists
    """
    from navsim.planning.simulation.planner.pdm_planner.scoring.scene_aggregator import SceneAggregator

    indexed = score_df.set_index("token")
    indexed["two_frame_extended_comfort"] = np.nan

    for now_frame, previous_frame in adjacent_mapping.items():
        updates = SceneAggregator(
            now_frame=now_frame,
            previous_frame=previous_frame,
            score_df=indexed,
            proposal_sampling=proposal_sampling,
        ).aggregate_scores(one_stage_only=True)

        for _, row in updates.iterrows():
            indexed.at[row["token"], "two_frame_extended_comfort"] = row["two_frame_extended_comfort"]

    return indexed.reset_index()
