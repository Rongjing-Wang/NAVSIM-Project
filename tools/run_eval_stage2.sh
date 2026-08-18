#!/usr/bin/env bash
# PDM-score eval of the released stage2 checkpoint on navtest.
#
# Run inside the rlaunch pod (needs the navsimtraincache mount for the VLM cache):
#   bash /data/navsim/VAR/tools/run_eval_stage2.sh                  # full navtest (12146 tokens)
#   MAX_SCENES=20 bash /data/navsim/VAR/tools/run_eval_stage2.sh    # smoke test
#   GPUS_PER_NODE=1 bash /data/navsim/VAR/tools/run_eval_stage2.sh  # single GPU
#   CHECKPOINT=/data/navsim/VAR/exp/var/train_stage2/08.11_18.15/lightning_logs/version_2/checkpoints/epoch-epoch=37-step-step=65436.ckpt \
#     bash /data/navsim/VAR/tools/run_eval_stage2.sh
#
# A Stage 3 checkpoint loads here unchanged: GRPO adds no parameters (its BC reference decoder
# lives in a plain list, so nn.Module never registers it) and the two state_dicts have identical
# key sets. Use /data/navsim/VAR/tools/run_eval_stage3.sh for those anyway -- it pins
# ddim_sampling_eta, which is the one config difference that changes the score, and keeps the
# output dirs apart.
set -euo pipefail

PYTHON=/data/conda/envs/VAR/bin/python
# Baseline artifact from ChainFlow-VLA; VAR has no checkpoints of its own yet.
CHECKPOINT="${CHECKPOINT:-/data/navsim/VAR/exp/var/train_stage3_grpo/08.17_19.08/lightning_logs/version_0/checkpoints/epoch-epoch=01-step-step=2870.ckpt}"
METRIC_CACHE=/mnt/tf-mdriver-jfs/dataset/navsim/mdriver_release/metric_cache

# Precomputed InternVL hidden states. Verified to hold last_hidden_state
# [2800, 1536] float32 under <log>/<token>/internvl_feature.gz, which is exactly
# what the diffusion decoder consumes -- no need to regenerate the ~180 GB.
VLM_CACHE=/mnt/navsimtraincache/navtest_recogdrive_vlm2B_traj_cache_first_forward

# The DINOv2 backbone weight in the agent config is a relative path, so the
# working directory has to be the repo root.
cd /data/navsim/VAR
source /data/navsim/VAR/tools/env.sh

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
  bash /data/navsim/VAR/scripts/evaluation/run_chainflow_vla_pdm_score_evaluation.sh \
  2>&1 | tee "/data/navsim/VAR/exp/${EXPERIMENT_NAME}.log"
