"""Sanity-checks the EPDMS port against two trajectories whose sub-scores are known a priori.

The model scores ``two_frame_extended_comfort`` 0.62 and ``lane_keeping`` 0.85, both far below the
published range. Either the model really is that bad, or the port is. Two references settle it:

* **human** -- the logged human drive. A real driver stays in the lane, obeys lights and is
  temporally consistent, so NC/DAC/DDC/TLC/LK/HC/TFEC all have to come out near 1.0.
* **pdm_closed** -- the privileged planner from the v1 metric cache, temporally consistent by
  construction.

If a sub-metric is low for *both* references, that sub-metric's port is wrong. No GPU and no model
inference: the human trajectory comes from the ``Scene``, the PDM-closed one from the v1 metric
cache, and both go through the same simulator, scorer and aggregation path the real evaluation uses.

``ego_progress`` is the one number that is *not* interpretable here: it is normalized over the
scored proposal set, which is ``[pdm_closed, human]`` instead of ``[pdm_closed, prediction]``.

    python navsim/planning/script/run_epdms_reference_check.py +num_logs=20 output_dir=/tmp/epdms_check
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import hydra
import numpy as np
import numpy.typing as npt
import pandas as pd
from hydra.utils import instantiate
from nuplan.planning.script.builders.logging_builder import build_logger
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from omegaconf import DictConfig

from navsim.common.dataloader import MetricCacheLoader, SceneFilter, SceneLoader
from navsim.evaluate.epdms_score import (
    aggregate_two_frame_comfort,
    build_human_trajectory,
    build_past_human_trajectory,
    compute_final_scores,
    infer_adjacent_mapping,
)
from navsim.evaluate.pdm_score import get_trajectory_as_array, transform_trajectory
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics_v2 import (
    acceleration_threshold,
    calculate_rms,
    extract_features,
    jerk_threshold,
    yaw_accel_threshold,
    yaw_rate_threshold,
)
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer_v2 import PDMScorerV2
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums_v2 import WeightedMetricIndexV2

logger = logging.getLogger(__name__)

CONFIG_PATH = "config/pdm_scoring"
CONFIG_NAME = "default_run_epdms_score_gpu"

SOURCES = ["pdm_closed", "human"]
SUB_METRICS = [
    "no_at_fault_collisions",
    "drivable_area_compliance",
    "driving_direction_compliance",
    "traffic_light_compliance",
    "ego_progress",
    "time_to_collision_within_bound",
    "lane_keeping",
    "history_comfort",
    "two_frame_extended_comfort",
]
THRESHOLDS = {
    "acceleration": acceleration_threshold,
    "jerk": jerk_threshold,
    "yaw_rate": yaw_rate_threshold,
    "yaw_accel": yaw_accel_threshold,
}


def evaluate_reference_sources(
    metric_cache: Any,
    scene: Any,
    proposal_sampling: TrajectorySampling,
    simulator: PDMSimulator,
    scorer: PDMScorerV2,
) -> Tuple[Dict[str, npt.NDArray[np.float64]], Dict[str, Dict[str, Any]]]:
    """
    Simulates and scores the PDM-closed and human trajectories exactly as the scorer would.
    :return: simulated ego states and single-row sub-score dicts, both keyed by source name
    """
    initial_ego_state = metric_cache.ego_state

    pdm_states = get_trajectory_as_array(metric_cache.trajectory, proposal_sampling, initial_ego_state.time_point)
    human_trajectory = transform_trajectory(build_human_trajectory(scene, proposal_sampling), initial_ego_state)
    human_states = get_trajectory_as_array(human_trajectory, proposal_sampling, initial_ego_state.time_point)

    simulated = simulator.simulate_proposals(np.stack([pdm_states, human_states]), initial_ego_state)
    results = scorer.score_proposals(
        simulated,
        metric_cache.observation,
        metric_cache.centerline,
        metric_cache.route_lane_ids,
        metric_cache.drivable_area_map,
        human_past_trajectory=build_past_human_trajectory(scene),
    )

    states = {source: simulated[idx] for idx, source in enumerate(SOURCES)}
    scores = {source: results[idx].iloc[0].to_dict() for idx, source in enumerate(SOURCES)}
    return states, scores


def rms_components(
    current_states: npt.NDArray[np.float64],
    previous_states: npt.NDArray[np.float64],
    observation_interval: float,
    interval_length: float,
) -> Dict[str, float]:
    """
    Same overlap window as ``SceneAggregator._compute_two_frame_comfort``, but returns the four RMS
    differences instead of the boolean, so a failure can be attributed to a specific threshold.
    """
    overlap_start = round(observation_interval / interval_length)
    current_overlap = current_states[None, :-overlap_start]
    previous_overlap = previous_states[None, overlap_start:]

    time_point_s = np.arange(current_overlap.shape[1]) * interval_length
    features_current = extract_features(current_overlap, time_point_s)
    features_previous = extract_features(previous_overlap, time_point_s)

    return {
        name: float(calculate_rms(features_current[name] - features_previous[name])[0]) for name in THRESHOLDS
    }


def collect_rows(cfg: DictConfig, simulator: PDMSimulator, scorer: PDMScorerV2) -> Tuple[List[Dict[str, Any]], int]:
    """
    Simulates and scores every sampled token. Sampling is log-wise: TFEC needs the temporally
    preceding token of the same log, so dropping tokens inside a log would silently remove the
    pairs being tested.
    """
    metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))
    scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    scene_loader = SceneLoader(
        sensor_blobs_path=Path(cfg.sensor_blobs_path),
        data_path=Path(cfg.navsim_log_path),
        scene_filter=scene_filter,
    )

    tokens_per_log = scene_loader.get_tokens_list_per_log()
    num_logs = int(getattr(cfg, "num_logs", 0))
    log_names = sorted(tokens_per_log)
    if num_logs > 0:
        log_names = log_names[:num_logs]

    metric_tokens = set(metric_cache_loader.tokens)
    tokens = [token for log in log_names for token in tokens_per_log[log] if token in metric_tokens]
    logger.info("Scoring %s tokens across %s logs.", len(tokens), len(log_names))

    rows: List[Dict[str, Any]] = []
    num_failed = 0
    for idx, token in enumerate(tokens):
        if idx % 200 == 0:
            logger.info("Token %s / %s", idx + 1, len(tokens))
        try:
            metric_cache = metric_cache_loader.get_from_token(token)
            states, scores = evaluate_reference_sources(
                metric_cache=metric_cache,
                scene=scene_loader.get_scene_from_token(token),
                proposal_sampling=simulator.proposal_sampling,
                simulator=simulator,
                scorer=scorer,
            )
        except Exception as error:  # a token that cannot be scored cannot be paired either
            logger.warning("Skipping token %s: %s", token, error)
            num_failed += 1
            continue

        rows.append(
            {
                "token": token,
                "log_name": scene_loader.scene_frames_dicts[token][0]["log_name"],
                "start_time": metric_cache.ego_state.time_point.time_s,
                **{f"states_{source}": states[source] for source in SOURCES},
                **{f"scores_{source}": scores[source] for source in SOURCES},
            }
        )

    return rows, num_failed


def summarize_source(
    rows: List[Dict[str, Any]],
    source: str,
    adjacent_mapping: Dict[str, str],
    proposal_sampling: TrajectorySampling,
) -> Dict[str, Any]:
    """
    Runs the production EPDMS aggregation for one trajectory source and adds a per-threshold TFEC
    breakdown, so a low TFEC can be attributed to a specific comfort component.
    """
    source_df = pd.DataFrame(
        [
            {
                "token": row["token"],
                "log_name": row["log_name"],
                "start_time": row["start_time"],
                **row[f"scores_{source}"],
            }
            for row in rows
        ]
    )
    source_df["ego_simulated_states"] = [row[f"states_{source}"] for row in rows]

    aggregated = aggregate_two_frame_comfort(source_df, adjacent_mapping, proposal_sampling)
    scored = compute_final_scores(aggregated, two_frame_index=WeightedMetricIndexV2.TWO_FRAME_EXTENDED_COMFORT)

    states_by_token = {row["token"]: row[f"states_{source}"] for row in rows}
    start_time_by_token = {row["token"]: row["start_time"] for row in rows}
    components = [
        rms_components(
            current_states=states_by_token[now_token],
            previous_states=states_by_token[previous_token],
            observation_interval=start_time_by_token[now_token] - start_time_by_token[previous_token],
            interval_length=proposal_sampling.interval_length,
        )
        for now_token, previous_token in adjacent_mapping.items()
    ]

    summary: Dict[str, Any] = {
        "source": source,
        "tokens": len(rows),
        "pairs": len(adjacent_mapping),
        "score": float(scored["score"].mean()),
    }
    for name in SUB_METRICS:
        summary[name] = float(scored[name].mean())
    for name, threshold in THRESHOLDS.items():
        values = np.array([component[name] for component in components], dtype=np.float64)
        summary[f"rms_{name}"] = float(values.mean())
        summary[f"p95_{name}"] = float(np.percentile(values, 95))
        summary[f"pass_{name}"] = float((values <= threshold).mean())
    return summary


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    """
    Reports every EPDMS sub-metric for the PDM-closed and human trajectories.
    """
    build_logger(cfg)
    simulator: PDMSimulator = instantiate(cfg.simulator)
    scorer: PDMScorerV2 = instantiate(cfg.scorer)
    proposal_sampling: TrajectorySampling = instantiate(cfg.proposal_sampling)

    rows, num_failed = collect_rows(cfg, simulator, scorer)
    if not rows:
        raise RuntimeError("No token could be scored; check metric_cache_path and the split.")

    adjacent_mapping = infer_adjacent_mapping(pd.DataFrame(rows)[["token", "log_name", "start_time"]])
    logger.info("Scored %s tokens (%s failed), paired %s.", len(rows), num_failed, len(adjacent_mapping))
    if not adjacent_mapping:
        raise RuntimeError("No adjacent token pair found; TFEC cannot be checked on this sample.")

    summary_df = pd.DataFrame(
        [summarize_source(rows, source, adjacent_mapping, proposal_sampling) for source in SOURCES]
    )

    save_path = Path(cfg.output_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    csv_path = save_path / "epdms_reference_check.csv"
    summary_df.to_csv(csv_path, index=False)

    print(f"\nEPDMS reference check -- {len(rows)} tokens, {len(adjacent_mapping)} adjacent pairs")
    print("ego_progress is normalized over [pdm_closed, human] here, so it is not comparable to a model run.\n")
    print(summary_df[["source", "tokens", "pairs", "score"] + SUB_METRICS].to_string(index=False))
    print()
    print("TFEC breakdown -- thresholds: " + ", ".join(f"{n}<={t}" for n, t in THRESHOLDS.items()))
    print(summary_df[["source"] + [f"pass_{n}" for n in THRESHOLDS]].to_string(index=False))
    print(summary_df[["source"] + [f"rms_{n}" for n in THRESHOLDS] + [f"p95_{n}" for n in THRESHOLDS]].to_string(index=False))
    print(f"\nSaved to {csv_path}")


if __name__ == "__main__":
    main()
