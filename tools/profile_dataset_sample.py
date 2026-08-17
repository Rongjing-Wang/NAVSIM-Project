"""Split the per-sample dataloader cost into its phases, to decide whether stage2 is
I/O-bound, CPU-bound in the workers, or GPU-bound.

Stage2 trains with `cache_path: null`, so nothing is read from a feature cache: every
sample re-runs `SceneLoader.get_scene_from_token` (nuplan logs + sensor blobs off
JuiceFS), then `compute_features`, which decodes 4 full-resolution cameras, resizes them
to 1148x672 and normalizes them to fp32 -- 37 MB of tensor per sample. That work happens
once per sample per epoch, 40 times over a 40-epoch run.

This prints the wall time of each phase for N tokens in a single process, plus the total
in-memory bytes of the feature dict, and compares the total against the per-sample CPU
budget a dataloader worker actually has.

The budget is not the wall-clock gap between steps. A rank must emit batch_size samples per
step, so with W workers it has W * step_time / batch_size of wall time per sample -- but the
W workers share only C cores, so the real ceiling is that times min(1, C/W). Three pod
shapes matter here:

    baseline (measured)  8 GPU / 48 CPU =  6 cores/rank -> 2570 ms/sample of CPU
    target (full run)    8 GPU / 72 CPU =  9 cores/rank -> 3855 ms/sample
    validation           2 GPU / 30 CPU = 15 cores/rank -> 4283 ms/sample

Pass --cores-per-rank for the pod the conclusion is about, not the one running the script.

Run in the pod (the wrapper sources tools/env.sh, which the config needs):
  bash tools/run_profile_dataset.sh --samples 24
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Dict, List

import hydra
import torch
from hydra.utils import instantiate

CONFIG_PATH = "../navsim/planning/script/config/training"
CONFIG_NAME = "default_training"


def _tensor_bytes(data: Dict[str, object]) -> int:
    return sum(
        value.element_size() * value.nelement()
        for value in data.values()
        if torch.is_tensor(value)
    )


def _percentiles(values: List[float]) -> str:
    ordered = sorted(values)
    n = len(ordered)
    return (
        f"mean {sum(ordered) / n * 1e3:7.1f}  "
        f"p50 {ordered[n // 2] * 1e3:7.1f}  "
        f"p90 {ordered[min(n - 1, int(0.9 * n))] * 1e3:7.1f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--agent", type=str, default="chainflow_vla_stage2")
    parser.add_argument("--split", type=str, default="navtrainval")
    parser.add_argument(
        "--vlm-cache",
        type=str,
        default="/mnt/navsimtraincache/navtrain_cache_traj_original",
    )
    parser.add_argument(
        "--max-logs",
        type=int,
        default=8,
        help="restrict SceneLoader to this many logs. Init over the full navtrainval split "
        "costs ~6 min and the per-sample cost does not depend on the split size. 0 = all.",
    )
    # Budget parameters. The defaults describe the target pod for the full run:
    # 8 GPU / 72 CPU = 9 cores per rank against 10 dataloader workers. The 92 min/epoch
    # baseline itself ran at 6 cores/rank (8 GPU / 48 CPU), so it was CPU-poorer than the
    # target. Override cores_per_rank when sizing a differently shaped pod.
    parser.add_argument("--step-time", type=float, default=2.57)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--cores-per-rank", type=int, default=9)
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)

    overrides = [
        f"agent={args.agent}",
        f"train_test_split={args.split}",
        f"agent.config.vlm_feature_cache_path={args.vlm_cache}",
    ]
    with hydra.initialize(config_path=CONFIG_PATH, version_base=None):
        cfg = hydra.compose(config_name=CONFIG_NAME, overrides=overrides)

    from navsim.common.dataloader import SceneLoader

    agent = instantiate(cfg.agent)
    feature_builders = agent.get_feature_builders()
    target_builders = agent.get_target_builders()

    scene_filter = instantiate(cfg.train_test_split.scene_filter)
    if scene_filter.log_names is None:
        scene_filter.log_names = list(cfg.train_logs)
    else:
        allowed = set(cfg.train_logs)
        scene_filter.log_names = [n for n in scene_filter.log_names if n in allowed]
    if args.max_logs > 0:
        scene_filter.log_names = scene_filter.log_names[: args.max_logs]
    print(f"logs: {len(scene_filter.log_names)}")

    t0 = time.perf_counter()
    scene_loader = SceneLoader(
        sensor_blobs_path=Path(cfg.sensor_blobs_path),
        data_path=Path(cfg.navsim_log_path),
        scene_filter=scene_filter,
        sensor_config=agent.get_sensor_config(),
    )
    print(f"SceneLoader init: {time.perf_counter() - t0:.1f} s, {len(scene_loader.tokens)} tokens\n")

    from navsim.planning.training.dataset import (
        _find_vlm_cache_spec,
        _maybe_add_vlm_cache_features,
    )

    vlm_spec = _find_vlm_cache_spec(feature_builders)
    if vlm_spec is None:
        print("note: VLM cache disabled for this agent\n")

    phases: Dict[str, List[float]] = {
        "get_scene_from_token": [],
        "get_agent_input": [],
        "compute_features": [],
        "vlm_cache_read": [],
        "compute_targets": [],
    }
    feature_bytes: List[int] = []
    per_key: Dict[str, int] = {}

    stride = max(1, len(scene_loader.tokens) // args.samples)
    tokens = scene_loader.tokens[::stride][: args.samples]

    for token in tokens:
        t = time.perf_counter()
        scene = scene_loader.get_scene_from_token(token)
        phases["get_scene_from_token"].append(time.perf_counter() - t)

        t = time.perf_counter()
        agent_input = scene.get_agent_input()
        phases["get_agent_input"].append(time.perf_counter() - t)

        features: Dict[str, object] = {}
        t = time.perf_counter()
        for builder in feature_builders:
            features.update(builder.compute_features(agent_input))
        phases["compute_features"].append(time.perf_counter() - t)

        t = time.perf_counter()
        _maybe_add_vlm_cache_features(
            features=features,
            vlm_cache_spec=vlm_spec,
            log_name=scene.scene_metadata.log_name,
            token=scene.scene_metadata.initial_token,
        )
        phases["vlm_cache_read"].append(time.perf_counter() - t)

        targets: Dict[str, object] = {}
        t = time.perf_counter()
        for builder in target_builders:
            targets.update(builder.compute_targets(scene))
        phases["compute_targets"].append(time.perf_counter() - t)

        feature_bytes.append(_tensor_bytes(features))
        for key, value in features.items():
            if torch.is_tensor(value):
                per_key[key] = value.element_size() * value.nelement()

    print(f"{'phase':24s} {'ms/sample':>40s}")
    total = 0.0
    for name, values in phases.items():
        total += sum(values) / len(values)
        print(f"{name:24s} {_percentiles(values):>40s}")
    print(f"{'TOTAL':24s} {'mean ' + f'{total * 1e3:7.1f}':>40s}")

    # A rank must produce batch_size samples per step to keep its GPU fed. With W workers it
    # has W * step_time of wall time per sample -- but the workers share only C cores, so the
    # real budget is (C / W) cores' worth of that.
    step_s, batch, workers = args.step_time, args.batch_size, args.workers
    cores_per_rank = args.cores_per_rank
    wall_budget = workers * step_s / batch
    cpu_budget = wall_budget * min(1.0, cores_per_rank / workers)
    print(
        f"\nbudget at {step_s} s/step, batch {batch}, {workers} workers, "
        f"{cores_per_rank} cores/rank:"
    )
    print(f"  wall time per sample     : {wall_budget * 1e3:7.0f} ms")
    print(f"  CPU time per sample      : {cpu_budget * 1e3:7.0f} ms  <-- the real ceiling")
    print(f"  measured                 : {total * 1e3:7.0f} ms")
    if total > cpu_budget:
        print(f"  => OVER by {total / cpu_budget:.2f}x: the dataloader cannot keep the GPU fed.")
    else:
        print(f"  => under, {total / cpu_budget * 100:.0f}% of budget: prefetch hides this.")
    print(f"single-process ceiling: {1.0 / total:.1f} samples/s\n")

    print(f"{'feature key':28s} {'MB':>8s}")
    for key, nbytes in sorted(per_key.items(), key=lambda kv: -kv[1]):
        print(f"{key:28s} {nbytes / 1e6:8.2f}")
    print(f"{'TOTAL':28s} {sum(feature_bytes) / len(feature_bytes) / 1e6:8.2f}")


if __name__ == "__main__":
    main()
