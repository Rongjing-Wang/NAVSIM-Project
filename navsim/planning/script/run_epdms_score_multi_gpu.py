"""EPDMS (NAVSIM v2) evaluation entrypoint.

Reuses ``run_pdm_score_multi_gpu``'s inference and DDP sharding verbatim -- the v1 and v2
numbers are only comparable if the trajectories being scored are identical -- and swaps in
``PDMScorerV2``. ``two_frame_extended_comfort`` needs the temporally adjacent token, so it
can only be resolved on rank 0 after all per-token rows are gathered.

The v1 metric cache is reused unchanged; the two v2-only inputs (human past and future
trajectory) are read from the ``Scene``.
"""

import logging
import os
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import hydra
import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
import torch.distributed as dist
from hydra.utils import instantiate
from nuplan.planning.script.builders.logging_builder import build_logger
from omegaconf import DictConfig

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataloader import MetricCacheLoader, SceneFilter, SceneLoader
from navsim.evaluate.epdms_score import (
    aggregate_two_frame_comfort,
    compute_final_scores,
    epdms_score,
    infer_adjacent_mapping,
)
from navsim.planning.script.run_pdm_score_multi_gpu import (
    _bool_cfg,
    _build_inference_dataset,
    _build_score_tasks,
    _filter_rank_predictions,
    _merge_prediction_batches,
    broadcast_object,
    dist_rank,
    dist_ready,
    dist_world_size,
    init_dist_from_torchrun,
)
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer_v2 import PDMScorerV2
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums_v2 import WeightedMetricIndexV2
from navsim.planning.training.agent_lightning_module import AgentLightningModule

logger = logging.getLogger(__name__)

CONFIG_PATH = "config/pdm_scoring"
CONFIG_NAME = "default_run_epdms_score_gpu"

# Carried per-token only to reach the TFEC aggregation; dropped before the CSV is written.
AGGREGATION_COLUMNS = ["ego_simulated_states", "weighted_metrics", "weighted_metrics_array"]


def run_epdms_score(args: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Scores one rank's share of tokens with the EPDMS sub-metrics.
    :param args: per-log tasks carrying the config and the model predictions
    :return: one row per token, TFEC still unfilled
    """
    node_id = int(os.environ.get("NODE_RANK", 0))
    logger.info("Starting EPDMS worker on node_id=%s", node_id)

    log_names = [str(task["log_file"]) for task in args]
    tokens = [token for task in args for token in task["tokens"]]
    cfg: DictConfig = args[0]["cfg"]
    merged_predictions: Dict[str, Any] = {}
    for task in args:
        merged_predictions.update(task["model_predictions"])

    simulator: PDMSimulator = instantiate(cfg.simulator)
    scorer: PDMScorerV2 = instantiate(cfg.scorer)
    metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))

    scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    scene_filter.log_names = log_names
    scene_filter.tokens = tokens
    scene_loader = SceneLoader(
        sensor_blobs_path=Path(cfg.sensor_blobs_path),
        data_path=Path(cfg.navsim_log_path),
        scene_filter=scene_filter,
    )

    tokens_to_evaluate = list(set(scene_loader.tokens) & set(metric_cache_loader.tokens))
    score_rows: List[Dict[str, Any]] = []
    for idx, token in enumerate(tokens_to_evaluate):
        logger.info("Processing scenario %s / %s on node_id=%s", idx + 1, len(tokens_to_evaluate), node_id)
        log_name = scene_loader.scene_frames_dicts[token][0]["log_name"]
        score_row: Dict[str, Any] = {"token": token, "log_name": log_name, "valid": True}
        try:
            metric_cache = metric_cache_loader.get_from_token(token)
            scene = scene_loader.get_scene_from_token(token)
            epdms_result, ego_simulated_states = epdms_score(
                metric_cache=metric_cache,
                model_trajectory=merged_predictions[token]["trajectory"],
                scene=scene,
                future_sampling=simulator.proposal_sampling,
                simulator=simulator,
                scorer=scorer,
            )
            score_row.update(epdms_result.iloc[0].to_dict())
            # v1's MetricCache has no `timepoint`; the scenario's start_time is by construction
            # the initial ego state's time point, so this is the same value.
            score_row["start_time"] = metric_cache.ego_state.time_point.time_s
            score_row["ego_simulated_states"] = ego_simulated_states

        except Exception:
            logger.warning("----------- Agent failed for token %s:", token)
            traceback.print_exc()
            score_row["valid"] = False

        score_rows.append(score_row)

    return score_rows


def finalize_scores(score_rows: List[Dict[str, Any]], proposal_sampling) -> pd.DataFrame:
    """
    Fills TFEC from adjacent token pairs and folds it into the EPDMS weighted average.

    Both unpaired-token policies are reported, because on navtest ~17% of tokens have no
    temporally adjacent frame and the choice is worth roughly 2 EPDMS points: ``score`` waives
    the TFEC weight (denominator 14), ``score_unpaired_zero`` keeps it (denominator 16).

    Invalid tokens carry no simulated states, so they are held out of the aggregation and
    rejoined with a NaN score, which the reported average skips.
    :param score_rows: gathered per-token rows
    :param proposal_sampling: sampling of the scored horizon
    :return: dataframe with ``score`` and ``score_unpaired_zero`` columns
    """
    score_df = pd.DataFrame(score_rows)
    valid_df = score_df[score_df["valid"]].reset_index(drop=True)
    invalid_df = score_df[~score_df["valid"]].reset_index(drop=True)

    adjacent_mapping = infer_adjacent_mapping(valid_df)
    logger.info("Paired %s / %s tokens for two-frame extended comfort.", len(adjacent_mapping), len(valid_df))

    aggregated_df = aggregate_two_frame_comfort(valid_df, adjacent_mapping, proposal_sampling)
    two_frame_index = WeightedMetricIndexV2.TWO_FRAME_EXTENDED_COMFORT
    valid_df = compute_final_scores(aggregated_df, two_frame_index, unpaired_policy="waive")
    valid_df["score_unpaired_zero"] = compute_final_scores(
        aggregated_df, two_frame_index, unpaired_policy="penalize"
    )["score"]
    valid_df = valid_df.drop(columns=[c for c in AGGREGATION_COLUMNS if c in valid_df.columns])

    if invalid_df.empty:
        return valid_df

    invalid_df = invalid_df.drop(columns=[c for c in AGGREGATION_COLUMNS if c in invalid_df.columns])
    return pd.concat([valid_df, invalid_df], ignore_index=True)


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    """
    Main entrypoint for running EPDMS evaluation.
    """
    os.environ["CHAINFLOW_ENABLE_RAY"] = "0"
    init_dist_from_torchrun()
    build_logger(cfg)
    pl.seed_everything(int(cfg.seed), workers=True)
    logger.info("Global Seed set to %s", cfg.seed)
    torch.backends.cudnn.benchmark = False
    if _bool_cfg(getattr(cfg, "deterministic", False)):
        torch.use_deterministic_algorithms(True, warn_only=True)

    agent: AbstractAgent = instantiate(cfg.agent)
    agent.initialize()

    scene_loader_inference, dataloader = _build_inference_dataset(cfg, agent)
    trainer = pl.Trainer(**cfg.trainer.params)
    predictions = trainer.predict(AgentLightningModule(agent=agent), dataloader, return_predictions=True)

    if dist_ready():
        dist.barrier()

    rank = dist_rank()
    eval_timestamp = broadcast_object(datetime.now().strftime("%Y.%m.%d.%H.%M.%S") if rank == 0 else None, src=0)

    metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))
    local_predictions, tokens_to_evaluate = _filter_rank_predictions(
        predictions=_merge_prediction_batches(predictions),
        scene_loader=scene_loader_inference,
        metric_cache_loader=metric_cache_loader,
        rank=rank,
        world_size=dist_world_size(),
    )
    logger.info(
        "Rank %s starting local EPDMS scoring for %s / %s predicted scenarios...",
        rank,
        len(local_predictions),
        len(tokens_to_evaluate),
    )

    data_points = _build_score_tasks(cfg, scene_loader_inference, local_predictions)
    score_rows = run_epdms_score(data_points) if data_points else []

    gathered_score_rows: List[Any] = [None for _ in range(dist_world_size())]
    if dist_ready():
        dist.all_gather_object(gathered_score_rows, score_rows)
    else:
        gathered_score_rows = [score_rows]

    if rank != 0:
        return None

    epdms_df = finalize_scores(
        [row for rank_rows in gathered_score_rows for row in rank_rows],
        instantiate(cfg.proposal_sampling),
    )

    num_successful_scenarios = int(epdms_df["valid"].sum())
    average_row = epdms_df.drop(columns=["token", "log_name", "valid"]).mean(skipna=True)
    average_row["token"] = "average"
    average_row["log_name"] = ""
    average_row["valid"] = epdms_df["valid"].all()
    epdms_df.loc[len(epdms_df)] = average_row

    save_path = Path(cfg.output_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    csv_path = save_path / f"{eval_timestamp}_epdms.csv"
    epdms_df.to_csv(csv_path, index=False)

    logger.info(
        """
        Finished running EPDMS evaluation.
            Number of successful scenarios: %s.
            Number of failed scenarios: %s.
            Final average EPDMS of valid results: %s.
            Results are stored in: %s.

            All scores:
            %s
        """,
        num_successful_scenarios,
        len(epdms_df) - 1 - num_successful_scenarios,
        np.nanmean(epdms_df["score"].to_numpy()[:-1]),
        csv_path,
        average_row,
    )


if __name__ == "__main__":
    main()
