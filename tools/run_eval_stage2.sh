#!/usr/bin/env bash
# PDM-score eval of the released stage2 checkpoint on navtest.
#
# Run inside the rlaunch pod (needs the navsimtraincache mount for the VLM cache):
#   bash tools/run_eval_stage2.sh                  # full navtest (12146 tokens)
#   MAX_SCENES=20 bash tools/run_eval_stage2.sh    # smoke test
#   GPUS_PER_NODE=1 bash tools/run_eval_stage2.sh  # single GPU
#   CHECKPOINT=exp/.../epoch-epoch=39-step-step=86080.ckpt bash tools/run_eval_stage2.sh
#
# AGENT must match the config the checkpoint was trained under. A Stage 3 checkpoint carries
# a head that chainflow_vla_stage2 never builds, so the strict load fails -- eval those with
#   AGENT=chainflow_vla_stage3_grpo bash tools/run_eval_stage2.sh
set -euo pipefail

REPO=/data/navsim/VAR
PYTHON=/data/conda/envs/VAR/bin/python
# Baseline artifact from ChainFlow-VLA; VAR has no checkpoints of its own yet.
CHECKPOINT="${CHECKPOINT:-/data/navsim/ChainFlow-VLA/exp/chainflow_vla/train_stage2/08.05_10.36/lightning_logs/version_2/checkpoints/epoch-epoch=39-step-step=86040.ckpt}"
METRIC_CACHE=/mnt/tf-mdriver-jfs/dataset/navsim/mdriver_release/metric_cache

# Precomputed InternVL hidden states. Verified to hold last_hidden_state
# [2800, 1536] float32 under <log>/<token>/internvl_feature.gz, which is exactly
# what the diffusion decoder consumes -- no need to regenerate the ~180 GB.
VLM_CACHE=/mnt/navsimtraincache/navtest_recogdrive_vlm2B_traj_cache_first_forward

# The DINOv2 backbone weight in the agent config is a relative path, so the
# working directory has to be the repo root.
cd "${REPO}"
source tools/env.sh

EXPERIMENT_NAME="${EXPERIMENT_NAME:-navtest_stage2}"
GPUS_PER_NODE="${GPUS_PER_NODE:-$(nvidia-smi -L | wc -l)}"

overrides="${EVAL_EXTRA_OVERRIDES:-}"
if [[ -n "${MAX_SCENES:-}" ]]; then
  overrides="${overrides} train_test_split.scene_filter.max_scenes=${MAX_SCENES}"
fi

PYTHON_BIN="${PYTHON}" \
AGENT="${AGENT:-chainflow_vla_stage2}" \
CHECKPOINT_PATH="${CHECKPOINT}" \
METRIC_CACHE_PATH="${METRIC_CACHE}" \
VLM_FEATURE_CACHE_PATH="${VLM_CACHE}" \
GPUS_PER_NODE="${GPUS_PER_NODE}" \
EXPERIMENT_NAME="${EXPERIMENT_NAME}" \
EVAL_EXTRA_OVERRIDES="${overrides}" \
  bash scripts/evaluation/run_chainflow_vla_pdm_score_evaluation.sh \
  2>&1 | tee "${REPO}/exp/${EXPERIMENT_NAME}.log"
