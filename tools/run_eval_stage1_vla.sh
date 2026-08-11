#!/usr/bin/env bash
# VAR Stage 1 eval: the standalone VLA (InternVL3-2B) predicts the 4s trajectory as
# text, scored directly by PDM. No AR proposals / DiT / learned scorer -- this is the
# number to compare against ReCogDrive's ReCogDrive-Base-VLM (84.1).
#
# Run inside the rlaunch pod:
#   bash tools/run_eval_stage1_vla.sh                  # full navtest (12146 tokens)
#   MAX_SCENES=20 bash tools/run_eval_stage1_vla.sh    # smoke test
#   GPUS_PER_NODE=1 bash tools/run_eval_stage1_vla.sh  # single GPU
#   CHECKPOINT=/mnt/navsimtraincache/vlm_model/InternVL3-2B bash tools/run_eval_stage1_vla.sh
#
# Unlike the stage2/stage3 evals this one runs the VLM forward pass live, so it needs
# the raw camera jpgs under ${OPENSCENE_DATA_ROOT}/sensor_blobs/navtest -- the cached
# hidden states are useless here (they are the *input* to the DiT, not a trajectory).
set -euo pipefail

REPO=/data/navsim/VAR
PYTHON=/data/conda/envs/VAR/bin/python
# ReCogDrive's released VLA. VAR has not trained one of its own yet (Plan B).
CHECKPOINT="${CHECKPOINT:-/mnt/navsimtraincache/vlm_model/RecogDrive-VLM-2B-original}"
METRIC_CACHE=/mnt/tf-mdriver-jfs/dataset/navsim/mdriver_release/metric_cache

cd "${REPO}"
source tools/env.sh

EXPERIMENT_NAME="${EXPERIMENT_NAME:-navtest_stage1_vla}"
GPUS_PER_NODE="${GPUS_PER_NODE:-$(nvidia-smi -L | wc -l)}"

overrides="${EVAL_EXTRA_OVERRIDES:-}"
if [[ -n "${MAX_SCENES:-}" ]]; then
  overrides="${overrides} train_test_split.scene_filter.max_scenes=${MAX_SCENES}"
fi

PYTHON_BIN="${PYTHON}" \
AGENT=internvl_agent \
CHECKPOINT_PATH="${CHECKPOINT}" \
METRIC_CACHE_PATH="${METRIC_CACHE}" \
PROMPT_TYPE="${PROMPT_TYPE:-base}" \
CAM_TYPE="${CAM_TYPE:-single}" \
GPUS_PER_NODE="${GPUS_PER_NODE}" \
EXPERIMENT_NAME="${EXPERIMENT_NAME}" \
EVAL_EXTRA_OVERRIDES="${overrides}" \
  bash scripts/evaluation/run_internvl_agent_pdm_score_evaluation.sh \
  2>&1 | tee "${REPO}/exp/${EXPERIMENT_NAME}.log"
