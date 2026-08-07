#!/usr/bin/env python3
"""Overlay ground-truth and several checkpoints' predicted trajectories on one plot.

Reads a PDM-score eval csv, takes the worst-scoring tokens, and renders a 3x3
grid (8 cameras + BEV) per token with every trajectory drawn on the BEV cell.

Runs on CPU: AbstractAgent.compute_trajectory calls .numpy() without .cpu(),
so a CUDA model would raise.
"""
from __future__ import annotations

import argparse
import copy
import csv
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate
from matplotlib.lines import Line2D

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import AgentInput, Scene, SceneFilter, SensorConfig, Trajectory
from navsim.common.dataloader import SceneLoader
from navsim.planning.training.dataset import (
    VlmCacheSpec,
    _find_vlm_cache_spec,
    _maybe_add_vlm_cache_features,
)
from navsim.visualization.bev import add_configured_bev_on_ax, add_trajectory_to_bev_ax
from navsim.visualization.camera import add_camera_ax
from navsim.visualization.config import CAMERAS_PLOT_CONFIG, ELLIS_5, NEW_TAB_10, TAB_10, TRAJECTORY_CONFIG
from navsim.visualization.plots import configure_all_ax, configure_bev_ax

REPO_ROOT = Path(__file__).resolve().parents[1]
AGENT_CONFIG_DIR = REPO_ROOT / "navsim" / "planning" / "script" / "config" / "common" / "agent"

HUMAN_COLOR = NEW_TAB_10[4]
PRED_COLORS = [ELLIS_5[0], TAB_10[0], TAB_10[4], TAB_10[1], TAB_10[9]]

# All 8 cameras at the current frame (history index 3). The agent's own sensor
# config only loads 4, which is not enough to fill the 3x3 grid.
PLOT_SENSOR_CONFIG = SensorConfig(
    cam_f0=[3],
    cam_l0=[3],
    cam_l1=[3],
    cam_l2=[3],
    cam_r0=[3],
    cam_r1=[3],
    cam_r2=[3],
    cam_b0=[3],
    lidar_pc=[],
)

METRIC_COLUMNS = [
    "no_at_fault_collisions",
    "drivable_area_compliance",
    "ego_progress",
    "time_to_collision_within_bound",
    "comfort",
    "driving_direction_compliance",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-csv", type=Path, required=True, help="PDM eval csv (token,log_name,...,score)")
    parser.add_argument("--worst", type=int, default=5, help="render the N lowest-scoring tokens")
    parser.add_argument("--tokens", type=str, default="", help="comma-separated tokens, overrides --worst")
    parser.add_argument("--ckpt", action="append", default=[], metavar="NAME=PATH", required=True)
    parser.add_argument("--agent", type=str, default="chainflow_vla_stage1")
    parser.add_argument("--vlm-cache", type=str, default="", help="VLM feature cache root, required for stage2")
    parser.add_argument("--split", type=str, default="test", help="navsim_logs/sensor_blobs subdirectory")
    parser.add_argument("--out-dir", type=Path, default=Path("exp/viz"))
    return parser.parse_args()


def parse_ckpts(raw: List[str]) -> List[Tuple[str, Path]]:
    ckpts: List[Tuple[str, Path]] = []
    for item in raw:
        if "=" not in item:
            raise SystemExit(f"--ckpt expects NAME=PATH, got: {item}")
        name, path = item.split("=", 1)
        resolved = Path(path).expanduser().resolve()
        if not resolved.is_file():
            raise SystemExit(f"checkpoint not found: {resolved}")
        ckpts.append((name, resolved))
    return ckpts


def select_rows(eval_csv: Path, worst: int, tokens: str) -> List[Dict[str, str]]:
    with open(eval_csv, newline="") as f:
        rows = [row for row in csv.DictReader(f) if row["token"] != "average"]

    if tokens:
        wanted = [t.strip() for t in tokens.split(",") if t.strip()]
        by_token = {row["token"]: row for row in rows}
        missing = [t for t in wanted if t not in by_token]
        if missing:
            raise SystemExit(f"tokens absent from {eval_csv}: {missing}")
        return [by_token[t] for t in wanted]

    return sorted(rows, key=lambda row: float(row["score"]))[:worst]


def build_agent(agent_name: str, ckpt_path: Path, vlm_cache: str) -> AbstractAgent:
    overrides = [
        # batch_size interpolates ${dataloader.params.batch_size}, which does not
        # exist when the agent config is composed on its own.
        "batch_size=null",
        "lr_args=null",
        "scheduler_args=null",
        "progress_bar=false",
        "enable_ray=false",
        f"checkpoint_path={ckpt_path}",
    ]
    if vlm_cache:
        overrides.append(f"config.vlm_feature_cache_path={vlm_cache}")

    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=str(AGENT_CONFIG_DIR)):
        cfg = compose(config_name=agent_name, overrides=overrides)

    agent: AbstractAgent = instantiate(cfg)
    agent.initialize()
    agent.eval()
    return agent


def predict(
    agent: AbstractAgent,
    builders: List[Any],
    vlm_spec: Optional[VlmCacheSpec],
    agent_input: AgentInput,
    log_name: str,
    token: str,
) -> Trajectory:
    """compute_trajectory cannot be used: it never injects vlm_hidden_state, and
    the stage2 diffusion decoder raises without it."""
    features: Dict[str, torch.Tensor] = {}
    for builder in builders:
        features.update(builder.compute_features(agent_input))
    _maybe_add_vlm_cache_features(features, vlm_spec, log_name, token)
    features = {key: value.unsqueeze(0) for key, value in features.items()}

    with torch.no_grad():
        poses = agent.forward(features)["trajectory"].squeeze(0).numpy()
    return Trajectory(poses)


def plot_token(scene: Scene, trajectories: List[Tuple[str, Trajectory, str]]) -> plt.Figure:
    frame_idx = scene.scene_metadata.num_history_frames - 1
    frame = scene.frames[frame_idx]
    fig, ax = plt.subplots(3, 3, figsize=CAMERAS_PLOT_CONFIG["figure_size"])

    add_camera_ax(ax[0, 0], frame.cameras.cam_l0)
    add_camera_ax(ax[0, 1], frame.cameras.cam_f0)
    add_camera_ax(ax[0, 2], frame.cameras.cam_r0)

    add_camera_ax(ax[1, 0], frame.cameras.cam_l1)
    add_configured_bev_on_ax(ax[1, 1], scene.map_api, frame)
    add_camera_ax(ax[1, 2], frame.cameras.cam_r1)

    add_camera_ax(ax[2, 0], frame.cameras.cam_l2)
    add_camera_ax(ax[2, 1], frame.cameras.cam_b0)
    add_camera_ax(ax[2, 2], frame.cameras.cam_r2)

    handles: List[Line2D] = []
    for label, trajectory, color in trajectories:
        config = copy.deepcopy(TRAJECTORY_CONFIG["agent"])
        config["fill_color"] = color
        config["line_color"] = color
        add_trajectory_to_bev_ax(ax[1, 1], trajectory, config)
        handles.append(Line2D([], [], color=color, marker="o", markersize=4, label=label))
    ax[1, 1].legend(handles=handles, loc="upper right", fontsize=8, framealpha=0.8)

    configure_all_ax(ax)
    configure_bev_ax(ax[1, 1])
    fig.tight_layout()
    fig.subplots_adjust(wspace=0.01, hspace=0.01, left=0.01, right=0.99, top=0.99, bottom=0.01)
    return fig


def main() -> None:
    args = parse_args()
    ckpts = parse_ckpts(args.ckpt)
    rows = select_rows(args.eval_csv, args.worst, args.tokens)
    if not rows:
        raise SystemExit(f"no rows selected from {args.eval_csv}")

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    agents: List[Tuple[str, AbstractAgent, List[Any], Optional[VlmCacheSpec]]] = []
    for name, ckpt_path in ckpts:
        print(f"[viz] loading agent '{name}' from {ckpt_path}")
        agent = build_agent(args.agent, ckpt_path, args.vlm_cache)
        builders = agent.get_feature_builders()
        agents.append((name, agent, builders, _find_vlm_cache_spec(builders)))

    data_root = Path(os.environ["OPENSCENE_DATA_ROOT"])
    data_path = data_root / "navsim_logs" / args.split
    sensor_blobs_path = data_root / "sensor_blobs" / args.split

    # Restricting log_names keeps filter_scenes from unpickling all 147 navtest
    # logs, which takes minutes.
    scene_filter = SceneFilter(
        num_history_frames=4,
        num_future_frames=10,
        frame_interval=1,
        has_route=True,
        tokens=[row["token"] for row in rows],
        log_names=sorted({row["log_name"] for row in rows}),
    )
    print(f"[viz] scanning {len(scene_filter.log_names)} log(s) for {len(rows)} token(s)")
    plot_loader = SceneLoader(data_path, sensor_blobs_path, scene_filter, sensor_config=PLOT_SENSOR_CONFIG)
    infer_loader = SceneLoader(
        data_path, sensor_blobs_path, scene_filter, sensor_config=agents[0][1].get_sensor_config()
    )

    index_lines: List[str] = []
    for rank, row in enumerate(rows, start=1):
        token, score = row["token"], float(row["score"])
        print(f"[viz] {rank}/{len(rows)} token={token} score={score:.4f}")

        scene_plot = plot_loader.get_scene_from_token(token)
        agent_input = infer_loader.get_scene_from_token(token).get_agent_input()

        trajectories = [("human", scene_plot.get_future_trajectory(), HUMAN_COLOR)]
        for idx, (name, agent, builders, vlm_spec) in enumerate(agents):
            trajectory = predict(agent, builders, vlm_spec, agent_input, row["log_name"], token)
            trajectories.append((name, trajectory, PRED_COLORS[idx % len(PRED_COLORS)]))

        fig = plot_token(scene_plot, trajectories)
        out_path = out_dir / f"{rank:02d}_score{score:.3f}_{token}.png"
        fig.savefig(out_path, dpi=100)
        plt.close(fig)

        metrics = " ".join(f"{col}={row[col]}" for col in METRIC_COLUMNS if col in row)
        index_lines.append(f"{rank:02d} score={score:.4f} {token} {row['log_name']} {metrics}")

    (out_dir / "index.txt").write_text("\n".join(index_lines) + "\n")
    print(f"[viz] wrote {len(rows)} png(s) and index.txt to {out_dir}")


if __name__ == "__main__":
    main()
