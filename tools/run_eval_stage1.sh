#!/usr/bin/env bash
# PDM-score eval of the released stage1 checkpoint on navtest.
#
# Run inside the rlaunch pod:
#   bash tools/run_eval_stage1.sh                  # full navtest (12146 tokens)
#   MAX_SCENES=20 bash tools/run_eval_stage1.sh    # smoke test
#   GPUS_PER_NODE=1 bash tools/run_eval_stage1.sh  # single GPU
#   CHECKPOINT=exp/.../epoch-epoch=24-step-step=53800.ckpt bash tools/run_eval_stage1.sh
set -euo pipefail

REPO=/data/navsim/ChainFlow-VLA
PYTHON=/data/conda/envs/chainflow-vla/bin/python
CHECKPOINT="${CHECKPOINT:-/data/navsim/ChainFlow-VLA/exp/chainflow_vla/train_stage1/08.08_12.40/lightning_logs/version_0/checkpoints/epoch-epoch=24-step-step=53775.ckpt}"
METRIC_CACHE=/mnt/tf-mdriver-jfs/dataset/navsim/mdriver_release/metric_cache

# The DINOv2 backbone weight in the agent config is a relative path, so the
# working directory has to be the repo root.
cd "${REPO}"
source tools/env.sh

EXPERIMENT_NAME="${EXPERIMENT_NAME:-navtest_stage1}"

# Default to every GPU the pod was granted. Eval shards tokens by rank, so more
# ranks is a linear speedup.
GPUS_PER_NODE="${GPUS_PER_NODE:-$(nvidia-smi -L | wc -l)}"

overrides=""
if [[ -n "${MAX_SCENES:-}" ]]; then
  overrides="train_test_split.scene_filter.max_scenes=${MAX_SCENES}"
fi

PYTHON_BIN="${PYTHON}" \
AGENT=chainflow_vla_stage1 \
CHECKPOINT_PATH="${CHECKPOINT}" \
METRIC_CACHE_PATH="${METRIC_CACHE}" \
GPUS_PER_NODE="${GPUS_PER_NODE}" \
EXPERIMENT_NAME="${EXPERIMENT_NAME}" \
EVAL_EXTRA_OVERRIDES="${overrides}" \
  bash scripts/evaluation/run_chainflow_vla_pdm_score_evaluation.sh \
  2>&1 | tee "${REPO}/exp/${EXPERIMENT_NAME}.log"
