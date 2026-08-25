# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
import os
import pickle
import traceback
import uuid
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

import hydra
import numpy as np
import numpy.typing as npt
import pandas as pd
import pytorch_lightning as pl
import torch
import torch.distributed as dist
from hydra.utils import instantiate
from nuplan.planning.script.builders.logging_builder import build_logger
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataloader import MetricCacheLoader, SceneFilter, SceneLoader
from navsim.evaluate.pdm_score import pdm_score, pdm_score_all_proposals
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.training.agent_lightning_module import AgentLightningModule
from navsim.planning.training.dataset import Dataset

logger = logging.getLogger(__name__)

CONFIG_PATH = "config/pdm_scoring"
CONFIG_NAME = "default_run_pdm_score_gpu"
PDMScoreTask = Dict[str, Any]


def _bool_cfg(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _sub_scores(proposal_results: List[Any]) -> npt.NDArray[np.float32]:
    return np.array(
        [
            [
                result.no_at_fault_collisions,
                result.drivable_area_compliance,
                result.ego_progress,
                result.time_to_collision_within_bound,
                result.comfort,
                result.driving_direction_compliance,
            ]
            for result in proposal_results
        ],
        dtype=np.float32,
    )


def _ar_proposal_columns(
    metric_cache: Any,
    ar_proposals: npt.NDArray[np.float64],
    final_scores: npt.NDArray[np.float64],
    selected_idx: int,
    simulator: PDMSimulator,
    scorer: PDMScorer,
) -> Dict[str, Any]:
    """
    Score the pre-diffusion proposals, so the diffusion decoder's contribution to the candidate
    pool is separable from the AR decoder's.

    The two decoders are trained through different gradient paths -- TrajectoryDecoder hands
    ``proposal_list[-1].detach()`` to the diffusion decoder -- so a reward objective has to target
    one of them, and these columns say which one has traction. Mode index survives the diffusion
    step (the delta is added per mode), so the comparison is paired.
    """
    ar_results = pdm_score_all_proposals(
        metric_cache=metric_cache,
        proposals=ar_proposals,
        future_sampling=simulator.proposal_sampling,
        simulator=simulator,
        scorer=scorer,
    )
    ar_scores = np.array([result.score for result in ar_results], dtype=np.float64)
    return {
        "ar_mean_proposal_score": float(ar_scores.mean()),
        "ar_oracle_score": float(ar_scores.max()),
        # What the diffusion delta is worth, on the two numbers that matter: the mean is the
        # headroom a reward objective would be closing, the oracle is the ceiling it must not cost.
        "diffusion_mean_lift": float(final_scores.mean() - ar_scores.mean()),
        "diffusion_oracle_lift": float(final_scores.max() - ar_scores.max()),
        "diffusion_mode_improved_frac": float((final_scores > ar_scores + 1e-6).mean()),
        # The delta at the one mode that is actually deployed. Mode index survives diffusion, so
        # this is what the reported score would have been had the diffusion step been skipped and
        # the scorer's choice of mode kept. If it is >= `score`, the stage is subtractive at
        # deployment, not merely neutral on the pool.
        "ar_score_at_selected_mode": float(ar_scores[selected_idx]),
        "diffusion_selected_lift": float(final_scores[selected_idx] - ar_scores[selected_idx]),
        "_ar_true_scores": ar_scores.astype(np.float32),
        "_ar_true_subscores": _sub_scores(ar_results),
    }


def _noise_group_columns(
    group_scores: npt.NDArray[np.float64],
    selected_idx: int,
) -> Dict[str, Any]:
    """
    Summarize the reward spread *within* one anchor, from a ``[K, num_modes]`` reward array.

    This is the GRPO precondition and it is not the oracle gap. The oracle gap ranks the 64 modes,
    i.e. 64 different conditionings, and no per-mode objective can act on that ranking. A group
    that GRPO can form is one anchor's K draws, so the number that decides whether the objective
    has any gradient at all is the std of the reward over those K -- if it is 0 the advantage is 0
    for every mode, however low the scene's absolute score is.
    """
    num_groups = group_scores.shape[0]
    per_mode_std = group_scores.std(axis=0)
    per_mode_range = group_scores.max(axis=0) - group_scores.min(axis=0)
    per_mode_lift = group_scores.max(axis=0) - group_scores[0]
    return {
        "noise_groups": int(num_groups),
        # The three headline numbers. within_std_mean is what the advantage divides by; if
        # within_nonzero_frac is near 0 the group is degenerate and GRPO cannot start.
        "within_std_mean": float(per_mode_std.mean()),
        "within_range_mean": float(per_mode_range.mean()),
        "within_nonzero_frac": float((per_mode_range > 1e-6).mean()),
        # Headroom a per-mode objective could capture: how much better a mode's best draw is than
        # the draw it deploys today.
        "within_best_lift_mean": float(per_mode_lift.mean()),
        "within_std_at_selected": float(per_mode_std[selected_idx]),
        "within_best_lift_at_selected": float(per_mode_lift[selected_idx]),
        # Side by side with the across-anchor spread, so the two are never confused again.
        "across_mode_std_group0": float(group_scores[0].std()),
        "_group_true_scores": group_scores.astype(np.float32),
    }


def _noise_group_row(
    metric_cache: Any,
    noise_group_proposals: npt.NDArray[np.float64],
    selected_idx: int,
    simulator: PDMSimulator,
    scorer: PDMScorer,
) -> Dict[str, Any]:
    """Score K draws per anchor with the *eval* scorer, then summarize the within-anchor spread."""
    num_groups, num_modes = noise_group_proposals.shape[:2]
    flat = noise_group_proposals.reshape(num_groups * num_modes, *noise_group_proposals.shape[2:])
    # One simulate pass over K*modes. `pdm_score_all_proposals` re-aggregates each proposal against
    # the GT row alone, so the flattened call is per-proposal identical to K separate calls.
    results = pdm_score_all_proposals(
        metric_cache=metric_cache,
        proposals=flat,
        future_sampling=simulator.proposal_sampling,
        simulator=simulator,
        scorer=scorer,
    )
    group_scores = np.array([result.score for result in results], dtype=np.float64).reshape(
        num_groups, num_modes
    )
    return _noise_group_columns(group_scores, selected_idx)


# Column order of `get_sub_score`'s `scores` array, which is also PDMResults' field order, so the
# train-cache rows land in the same CSV columns as the eval ones.
_TRAIN_SCORE_COLUMNS = (
    "no_at_fault_collisions",
    "drivable_area_compliance",
    "ego_progress",
    "time_to_collision_within_bound",
    "comfort",
    "driving_direction_compliance",
    "score",
)


def _train_cache_row(cache_path: Path, prediction: Dict[str, Any]) -> Dict[str, Any]:
    """
    Score a token with the *training* reward rather than the eval one.

    navtrain's only metric cache (``ipad_metric_cache``) was pickled from
    ``train_metric_chache.MetricCache``, which has no ``trajectory`` field and carries
    ``pdm_progress`` instead, so ``pdm_score`` cannot read it at all. The way in is the reward the
    training loop itself uses, ``get_sub_score``, whose progress term normalizes against the cached
    ``pdm_progress`` instead of against the best proposal in the batch. That makes these numbers a
    different quantity from a navtest CSV -- they must not be compared to one -- and the right
    quantity for a diagnostic about a reward objective, since this is the reward Stage 3 optimizes.
    """
    from navsim.agents.chainflow_vla.utils.pdm_score import get_sub_score

    proposal_logits = np.asarray(prediction["proposal_logits"], dtype=np.float64)
    selected_idx = int(np.argmax(proposal_logits))

    # Group 0 is the deployment draw and `trajectory` is exactly `proposals[argmax(pdm_score)]`, so
    # one pass over the proposal set also yields the deployed score -- the two cannot disagree.
    groups = prediction.get("noise_group_proposals")
    if groups is None:
        groups = prediction["proposals"][None]

    # One `get_sub_score` call per group rather than one flattened call over all K: the scorer's
    # bare `except` sets TTC to 2.0 for every row of the call it fires in, so keeping each call at
    # one group of modes holds that blast radius to what training already has.
    group_sub_scores = np.stack(
        [np.asarray(get_sub_score(cache_path, group, True)[0], dtype=np.float64) for group in groups],
        axis=0,
    )  # [K, num_modes, len(_TRAIN_SCORE_COLUMNS)]
    group_scores = group_sub_scores[..., -1]

    true_scores = group_scores[0]
    oracle_idx = int(np.argmax(true_scores))
    top5 = np.argsort(-true_scores)[:5]
    row: Dict[str, Any] = {
        name: float(value)
        for name, value in zip(_TRAIN_SCORE_COLUMNS, group_sub_scores[0, selected_idx])
    }
    row.update(
        {
            "oracle_score": float(true_scores[oracle_idx]),
            "oracle_gap": float(true_scores[oracle_idx] - true_scores[selected_idx]),
            "mean_proposal_score": float(true_scores.mean()),
            "selector_hit": float(selected_idx == oracle_idx),
            "selector_top5_hit": float(selected_idx in top5),
            "_true_scores": true_scores.astype(np.float32),
            "_proposal_logits": proposal_logits.astype(np.float32),
            "_true_subscores": group_sub_scores[0, :, :-1].astype(np.float32),
        }
    )
    if group_scores.shape[0] >= 2:
        row.update(_noise_group_columns(group_scores, selected_idx))
        group_logits = prediction.get("noise_group_logits")
        if group_logits is not None:
            row.update(
                _deployed_lift_columns(
                    group_scores=group_scores,
                    group_logits=np.asarray(group_logits, dtype=np.float64),
                )
            )
    return row


def _deployed_lift_columns(
    group_scores: npt.NDArray[np.float64],
    group_logits: npt.NDArray[np.float64],
) -> Dict[str, Any]:
    """
    De-bias the deployed-mode lift by letting every draw pick its own mode.

    ``within_best_lift_at_selected`` holds the mode fixed at group 0's argmax, which conditions the
    comparison on "group 0's draw of this mode already looked best" and so understates the gain a
    better draw buys. Deployment does not work that way: a different draw produces different scorer
    logits and therefore may deploy a different mode. So the honest quantity is the spread of
    ``score(argmax_m logits_k[m])`` over k -- what the pipeline would actually ship if it had drawn
    k instead of 0.

    ``group_scores`` and ``group_logits`` are both ``[K, num_modes]``; row 0 is the deployment draw.
    """
    deployed_idcs = group_logits.argmax(axis=1)
    deployed = group_scores[np.arange(group_scores.shape[0]), deployed_idcs]
    return {
        "deployed_score_group0": float(deployed[0]),
        "deployed_std_over_groups": float(deployed.std()),
        "deployed_best_lift": float(deployed.max() - deployed[0]),
        "deployed_mean_lift": float(deployed.mean() - deployed[0]),
        "deployed_mode_stability": float((deployed_idcs == deployed_idcs[0]).mean()),
        "_group_proposal_logits": group_logits.astype(np.float32),
        "_group_deployed_idcs": deployed_idcs.astype(np.int32),
    }


def _oracle_diagnostic_row(
    metric_cache: Any,
    prediction: Dict[str, Any],
    selected_score: float,
    simulator: PDMSimulator,
    scorer: PDMScorer,
) -> Dict[str, Any]:
    """
    Compare the learned selector against a perfect one over the same proposal set.
    """
    proposals = prediction["proposals"]
    proposal_logits = np.asarray(prediction["proposal_logits"], dtype=np.float64)

    proposal_results = pdm_score_all_proposals(
        metric_cache=metric_cache,
        proposals=proposals,
        future_sampling=simulator.proposal_sampling,
        simulator=simulator,
        scorer=scorer,
    )
    true_scores = np.array([result.score for result in proposal_results], dtype=np.float64)

    selected_idx = int(np.argmax(proposal_logits))
    oracle_idx = int(np.argmax(true_scores))
    oracle_result = proposal_results[oracle_idx]
    top5 = np.argsort(-true_scores)[:5]
    predicted_order = np.argsort(-proposal_logits)

    row = {
        "oracle_score": float(true_scores[oracle_idx]),
        "oracle_gap": float(true_scores[oracle_idx] - selected_score),
        "mean_proposal_score": float(true_scores.mean()),
        "selector_hit": float(selected_idx == oracle_idx),
        "selector_top5_hit": float(selected_idx in top5),
        # How far the scorer has to be moved to promote the best proposal. Since
        # pdm_score == log(12 * predicted PDMS), a residual bounded by eps can only reorder
        # proposals whose logit gap is below 2 * eps -- these two columns size that bound.
        "oracle_rank_in_prediction": float(np.flatnonzero(predicted_order == oracle_idx)[0]),
        "logit_gap_to_oracle": float(proposal_logits[selected_idx] - proposal_logits[oracle_idx]),
        # Batched re-aggregation of the selected proposal must reproduce `score` exactly;
        # any drift between the two columns invalidates the oracle numbers.
        "selected_score_recomputed": float(true_scores[selected_idx]),
        "oracle_no_at_fault_collisions": oracle_result.no_at_fault_collisions,
        "oracle_drivable_area_compliance": oracle_result.drivable_area_compliance,
        "oracle_ego_progress": oracle_result.ego_progress,
        "oracle_time_to_collision_within_bound": oracle_result.time_to_collision_within_bound,
        "oracle_comfort": oracle_result.comfort,
        "oracle_driving_direction_compliance": oracle_result.driving_direction_compliance,
        # Underscore-prefixed entries are pulled out of the dataframe into a side pickle so
        # any further analysis of the selector runs offline instead of re-simulating.
        "_true_scores": true_scores.astype(np.float32),
        "_proposal_logits": proposal_logits.astype(np.float32),
        "_true_subscores": _sub_scores(proposal_results),
        # Same [64, 6] layout as `_true_subscores`, so the two can be differenced directly.
        "_pred_subprobs": np.asarray(prediction["proposal_subprobs"], dtype=np.float32),
    }

    if prediction.get("ar_proposals") is not None:
        row.update(
            _ar_proposal_columns(
                metric_cache=metric_cache,
                ar_proposals=prediction["ar_proposals"],
                final_scores=true_scores,
                selected_idx=selected_idx,
                simulator=simulator,
                scorer=scorer,
            )
        )
    if prediction.get("noise_group_proposals") is not None:
        row.update(
            _noise_group_row(
                metric_cache=metric_cache,
                noise_group_proposals=prediction["noise_group_proposals"],
                selected_idx=selected_idx,
                simulator=simulator,
                scorer=scorer,
            )
        )
    return row


def run_pdm_score(args: List[PDMScoreTask]) -> List[Dict[str, Any]]:
    """
    Helper function to run PDMS evaluation.
    """
    node_id = int(os.environ.get("NODE_RANK", 0))
    thread_id = str(uuid.uuid4())
    logger.info("Starting worker in thread_id=%s, node_id=%s", thread_id, node_id)

    log_names = [str(task["log_file"]) for task in args]
    tokens = [token for task in args for token in task["tokens"]]
    cfg: DictConfig = args[0]["cfg"]
    merged_predictions: Dict[str, Any] = {}
    for task in args:
        merged_predictions.update(task["model_predictions"])

    simulator: PDMSimulator = instantiate(cfg.simulator)
    scorer: PDMScorer = instantiate(cfg.scorer)
    metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))
    train_metric_cache = _bool_cfg(getattr(cfg, "train_metric_cache", False))

    scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    scene_filter.log_names = log_names
    scene_filter.tokens = tokens
    scene_loader = SceneLoader(
        sensor_blobs_path=Path(cfg.sensor_blobs_path),
        data_path=Path(cfg.navsim_log_path),
        scene_filter=scene_filter,
    )

    tokens_to_evaluate = list(set(scene_loader.tokens) & set(metric_cache_loader.tokens))
    pdm_results: List[Dict[str, Any]] = []
    for idx, token in enumerate(tokens_to_evaluate):
        logger.info(
            "Processing scenario %s / %s in thread_id=%s, node_id=%s",
            idx + 1,
            len(tokens_to_evaluate),
            thread_id,
            node_id,
        )
        scene_dict_list = scene_loader.scene_frames_dicts[token]
        log_name = scene_dict_list[0]["log_name"]
        score_row: Dict[str, Any] = {"token": token, "log_name": log_name, "valid": True}
        try:
            prediction = merged_predictions[token]
            if train_metric_cache:
                score_row.update(
                    _train_cache_row(
                        cache_path=metric_cache_loader.metric_cache_paths[token],
                        prediction=prediction,
                    )
                )
            else:
                metric_cache = metric_cache_loader.get_from_token(token)
                trajectory = prediction["trajectory"]
                pdm_result = pdm_score(
                    metric_cache=metric_cache,
                    model_trajectory=trajectory,
                    future_sampling=simulator.proposal_sampling,
                    simulator=simulator,
                    scorer=scorer,
                )
                score_row.update(asdict(pdm_result))
                if "proposals" in prediction:
                    score_row.update(
                        _oracle_diagnostic_row(
                            metric_cache=metric_cache,
                            prediction=prediction,
                            selected_score=pdm_result.score,
                            simulator=simulator,
                            scorer=scorer,
                        )
                    )

        except Exception:
            logger.warning("----------- Agent failed for token %s:", token)
            traceback.print_exc()
            score_row["valid"] = False

        pdm_results.append(score_row)

    return pdm_results


def dist_ready() -> bool:
    return dist.is_available() and dist.is_initialized()

def init_dist_from_torchrun() -> None:
    world_size = int(os.getenv("WORLD_SIZE", "1"))
    if world_size <= 1 or dist_ready():
        return
    local_rank = int(os.getenv("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")


def dist_rank() -> int:
    if dist_ready():
        return dist.get_rank()
    return int(os.getenv("RANK", "0"))


def dist_world_size() -> int:
    if dist_ready():
        return dist.get_world_size()
    return int(os.getenv("WORLD_SIZE", "1"))


def broadcast_object(obj: Any, src: int = 0) -> Any:
    if not dist_ready():
        return obj
    payload = [obj if dist_rank() == src else None]
    dist.broadcast_object_list(payload, src=src)
    return payload[0]


def _build_inference_dataset(cfg: DictConfig, agent: AbstractAgent) -> Tuple[SceneLoader, DataLoader]:
    scene_filter = instantiate(cfg.train_test_split.scene_filter)
    scene_loader = SceneLoader(
        sensor_blobs_path=Path(cfg.sensor_blobs_path),
        data_path=Path(cfg.navsim_log_path),
        scene_filter=scene_filter,
        sensor_config=agent.get_sensor_config(),
    )
    dataset = Dataset(
        scene_loader=scene_loader,
        feature_builders=agent.get_feature_builders(),
        target_builders=agent.get_target_builders(),
        cache_path=None,
        force_cache_computation=False,
        append_token_to_batch=True,
    )
    return scene_loader, DataLoader(dataset, **cfg.dataloader.params, shuffle=False)


def _merge_prediction_batches(predictions: Any) -> Dict[str, Any]:
    merged_predictions: Dict[str, Any] = {}
    for prediction_by_token in predictions or []:
        if not isinstance(prediction_by_token, Mapping):
            raise RuntimeError(f"Expected dict from predict_step, got {type(prediction_by_token)!r}")
        merged_predictions.update(prediction_by_token)
    return merged_predictions


def _filter_rank_predictions(
    predictions: Dict[str, Any],
    scene_loader: SceneLoader,
    metric_cache_loader: MetricCacheLoader,
    rank: int,
    world_size: int,
) -> Tuple[Dict[str, Any], List[str]]:
    metric_tokens = set(metric_cache_loader.tokens)
    tokens_to_evaluate = [token for token in scene_loader.tokens if token in metric_tokens]
    rank_tokens = {
        token for idx, token in enumerate(tokens_to_evaluate) if idx % world_size == rank
    }
    return (
        {
            token: prediction
            for token, prediction in predictions.items()
            if token in rank_tokens
        },
        tokens_to_evaluate,
    )


def _build_score_tasks(
    cfg: DictConfig,
    scene_loader: SceneLoader,
    local_predictions: Dict[str, Any],
) -> List[PDMScoreTask]:
    return [
        {
            "cfg": cfg,
            "log_file": log_file,
            "tokens": [token for token in tokens_list if token in local_predictions],
            "model_predictions": {
                token: local_predictions[token]
                for token in tokens_list
                if token in local_predictions
            },
        }
        for log_file, tokens_list in scene_loader.get_tokens_list_per_log().items()
        if any(token in local_predictions for token in tokens_list)
    ]


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    """
    Main entrypoint for running PDMS evaluation.
    """
    # Disable agent-side Ray worker pools in this DDP evaluation entrypoint.
    os.environ["CHAINFLOW_ENABLE_RAY"] = "0"
    init_dist_from_torchrun()
    build_logger(cfg)
    logger.info("CHAINFLOW_ENABLE_RAY=0: agent Ray disabled for multi-GPU evaluation.")
    pl.seed_everything(int(cfg.seed), workers=True)
    logger.info("Global Seed set to %s", cfg.seed)
    torch.backends.cudnn.benchmark = False
    if _bool_cfg(getattr(cfg, "deterministic", False)):
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:
            torch.use_deterministic_algorithms(True)

    subscore_root = os.getenv("SUBSCORE_PATH") or str(cfg.output_dir)
    dump_root = Path(subscore_root) / "navsim1_pdm_scores" / cfg.experiment_name

    agent: AbstractAgent = instantiate(cfg.agent)
    agent.initialize()

    oracle_diagnostic = _bool_cfg(getattr(cfg, "oracle_diagnostic", False))
    ar_proposal_diagnostic = _bool_cfg(getattr(cfg, "ar_proposal_diagnostic", False))
    # Score with the training reward (`get_sub_score` on a `pdm_progress`-carrying cache) instead
    # of the eval one. Required for any navtrain split: `ipad_metric_cache` was pickled from a
    # different `MetricCache` dataclass and `pdm_score` cannot read it.
    train_metric_cache = _bool_cfg(getattr(cfg, "train_metric_cache", False))
    if train_metric_cache and ar_proposal_diagnostic:
        raise ValueError(
            "ar_proposal_diagnostic scores through pdm_score_all_proposals, which needs the eval "
            "metric cache; it cannot be combined with train_metric_cache=true."
        )
    # Single knob, read off the agent config the decoder itself reads, so the two can never
    # disagree about how many draws exist. The within-anchor columns need the scorer logits to
    # locate the deployed mode, which only the oracle path dumps.
    noise_groups = int(getattr(cfg.agent.config, "diffusion_noise_group_diagnostic", 0) or 0)
    # The AR columns are deltas against the post-diffusion proposal scores, so the oracle
    # diagnostic has to run for them to have anything to compare to. The train-cache path needs the
    # dump too: it locates the deployed mode from the scorer logits rather than re-scoring
    # `trajectory` separately.
    oracle_diagnostic = (
        oracle_diagnostic or ar_proposal_diagnostic or noise_groups >= 2 or train_metric_cache
    )
    if train_metric_cache:
        logger.info(
            "train_metric_cache=True: scoring with the training reward (get_sub_score). These "
            "scores normalize progress by the cached pdm_progress and are NOT comparable to a "
            "navtest eval CSV."
        )
    if oracle_diagnostic:
        logger.info("oracle_diagnostic=True: scoring every proposal to measure the selector gap.")
    if ar_proposal_diagnostic:
        logger.info("ar_proposal_diagnostic=True: also scoring the pre-diffusion AR proposals.")
    if noise_groups >= 2:
        logger.info(
            "diffusion_noise_group_diagnostic=%s: scoring %s draws per anchor to measure the "
            "within-anchor reward spread.",
            noise_groups,
            noise_groups,
        )

    scene_loader_inference, dataloader = _build_inference_dataset(cfg, agent)
    trainer = pl.Trainer(**cfg.trainer.params)
    predictions = trainer.predict(
        AgentLightningModule(
            agent=agent,
            dump_proposals=oracle_diagnostic,
            dump_ar_proposals=ar_proposal_diagnostic,
        ),
        dataloader,
        return_predictions=True,
    )

    if dist_ready():
        dist.barrier()

    rank = dist_rank()
    eval_timestamp = datetime.now().strftime("%Y.%m.%d.%H.%M.%S") if rank == 0 else None
    if rank == 0:
        dump_root.mkdir(parents=True, exist_ok=True)
    eval_timestamp = broadcast_object(eval_timestamp, src=0)
    if rank == 0:
        print(f"Per-rank subscore/trajectory shards saved under {dump_root}")

    metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))
    local_predictions, tokens_to_evaluate = _filter_rank_predictions(
        predictions=_merge_prediction_batches(predictions),
        scene_loader=scene_loader_inference,
        metric_cache_loader=metric_cache_loader,
        rank=rank,
        world_size=dist_world_size(),
    )

    rank_dump_dir = dump_root / f"{eval_timestamp}_rank_predictions"
    rank_dump_dir.mkdir(parents=True, exist_ok=True)
    rank_dump_path = rank_dump_dir / f"rank_{rank:05d}.pkl"
    with open(rank_dump_path, "wb") as f:
        pickle.dump(local_predictions, f)

    logger.info(
        "Rank %s starting local pdm scoring for %s / %s predicted scenarios...",
        rank,
        len(local_predictions),
        len(tokens_to_evaluate),
    )

    data_points = _build_score_tasks(cfg, scene_loader_inference, local_predictions)

    score_rows = run_pdm_score(data_points) if data_points else []
    gathered_score_rows = [None for _ in range(dist_world_size())]
    if dist_ready():
        dist.all_gather_object(gathered_score_rows, score_rows)
    else:
        gathered_score_rows = [score_rows]

    if rank != 0:
        return None

    score_rows = [row for rank_rows in gathered_score_rows for row in rank_rows]

    proposal_details = {
        row["token"]: {key[1:]: row.pop(key) for key in list(row) if key.startswith("_")}
        for row in score_rows
    }
    proposal_details = {token: detail for token, detail in proposal_details.items() if detail}
    if proposal_details:
        details_path = dump_root / f"{eval_timestamp}_proposal_scores.pkl"
        with open(details_path, "wb") as f:
            pickle.dump(proposal_details, f)
        logger.info(
            "Per-proposal true scores for %s tokens saved to %s",
            len(proposal_details),
            details_path,
        )

    pdm_score_df = pd.DataFrame(score_rows)
    num_successful_scenarios = int(pdm_score_df["valid"].sum())
    num_failed_scenarios = int(len(pdm_score_df) - num_successful_scenarios)
    average_row = pdm_score_df.drop(columns=["token", "log_name", "valid"]).mean(skipna=True)
    average_row["token"] = "average"
    average_row["log_name"] = ""
    average_row["valid"] = pdm_score_df["valid"].all()
    pdm_score_df.loc[len(pdm_score_df)] = average_row

    save_path = Path(cfg.output_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    csv_path = save_path / f"{eval_timestamp}.csv"
    pdm_score_df.to_csv(csv_path, index=False)

    logger.info(
        """
        Finished running evaluation.
            Number of successful scenarios: %s.
            Number of failed scenarios: %s.
            Final average score of valid results: %s.
            Results are stored in: %s.

            All scores:
            %s
        """,
        num_successful_scenarios,
        num_failed_scenarios,
        pdm_score_df["score"].mean(),
        csv_path,
        average_row,
    )


if __name__ == "__main__":
    main()
