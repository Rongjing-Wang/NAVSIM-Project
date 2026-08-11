#!/usr/bin/env bash
# PDM-score eval of a standalone VLA (InternVL) that emits the trajectory as text.
# This is VAR's Stage 1 eval path -- no AR proposals, no DiT, no learned scorer.
#
# Driven entirely by env vars so the concrete cluster paths live in
# tools/run_eval_stage1_vla.sh instead of being hardcoded here.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

log() { echo "[eval $(date '+%Y-%m-%d %H:%M:%S')] $*"; }

hydra_escape_value() {
  printf '%s' "$1" | sed 's/=/\\=/g'
}

PYTHON_BIN="${PYTHON_BIN:-python}"

export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
export NAVSIM_DEVKIT_ROOT="${NAVSIM_DEVKIT_ROOT:-${ROOT_DIR}}"
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-${ROOT_DIR}/exp}"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-${ROOT_DIR}/dataset}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-${OPENSCENE_DATA_ROOT}/maps}"
export NAVSIM_METRIC_CACHE_ROOT="${NAVSIM_METRIC_CACHE_ROOT:-${NAVSIM_EXP_ROOT}}"

export TORCH_NCCL_ENABLE_MONITORING=0
export NCCL_IB_DISABLE=0
export NCCL_P2P_DISABLE=0
export NCCL_SHM_DISABLE=0
export PYTHONPATH="${NAVSIM_DEVKIT_ROOT}:${PYTHONPATH:-}"

: "${CHECKPOINT_PATH:?Set CHECKPOINT_PATH=/path/to/vlm_model_dir}"

AGENT="${AGENT:-internvl_agent}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-eval_${AGENT}}"
TRAIN_TEST_SPLIT="${TRAIN_TEST_SPLIT:-navtest}"
METRIC_CACHE_PATH="${METRIC_CACHE_PATH:-${NAVSIM_METRIC_CACHE_ROOT}/metric_cache}"
PROMPT_TYPE="${PROMPT_TYPE:-base}"
CAM_TYPE="${CAM_TYPE:-single}"
GPUS_PER_NODE="${GPUS_PER_NODE:-1}"
EXPERIMENT_UID="${EXPERIMENT_UID:-$(date +%Y.%m.%d.%H.%M.%S)}"

cmd=(
  "${PYTHON_BIN}"
  -m
  torch.distributed.run
  --standalone
  "--nproc_per_node=${GPUS_PER_NODE}"
  "${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_pdm_score_internvl.py"
  "train_test_split=${TRAIN_TEST_SPLIT}"
  "agent=${AGENT}"
  "agent.checkpoint_path=$(hydra_escape_value "${CHECKPOINT_PATH}")"
  "agent.prompt_type=${PROMPT_TYPE}"
  "agent.cam_type=${CAM_TYPE}"
  "experiment_name=${EXPERIMENT_NAME}"
  "experiment_uid=${EXPERIMENT_UID}"
  "metric_cache_path=${METRIC_CACHE_PATH}"
)

if [[ -n "${EVAL_EXTRA_OVERRIDES:-}" ]]; then
  # shellcheck disable=SC2206
  extra_overrides=( ${EVAL_EXTRA_OVERRIDES} )
  cmd+=( "${extra_overrides[@]}" )
fi

log "agent=${AGENT} | split=${TRAIN_TEST_SPLIT} | gpus=${GPUS_PER_NODE}"
log "checkpoint=${CHECKPOINT_PATH}"
log "metric_cache_path=${METRIC_CACHE_PATH}"
log "openscene=${OPENSCENE_DATA_ROOT}"
log "maps=${NUPLAN_MAPS_ROOT}"
log "output=${NAVSIM_EXP_ROOT}/var/${EXPERIMENT_NAME}/${EXPERIMENT_UID}"
log "Executing:"
printf '%q ' "${cmd[@]}"
printf '\n'
"${cmd[@]}"
