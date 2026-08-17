#!/usr/bin/env bash
# EPDMS (NAVSIM v2) eval of a stage2 checkpoint on navtest.
#
# Reuses the v1 metric cache as-is -- EPDMS needs no cache rebuild. The v1 PDMS path
# (tools/run_eval_stage2.sh) is untouched and still runs; this is a parallel entrypoint.
#
# Run inside the rlaunch pod (needs the navsimtraincache mount for the VLM cache):
#   bash tools/run_eval_stage2_epdms.sh                  # full navtest (12146 tokens)
#   MAX_SCENES=20 bash tools/run_eval_stage2_epdms.sh    # smoke test
#   GPUS_PER_NODE=1 bash tools/run_eval_stage2_epdms.sh  # single GPU
#   CHECKPOINT=weights/stage_2/stage2_navtrainval_9485.ckpt bash tools/run_eval_stage2_epdms.sh
#
# TWO_FRAME_EXTENDED_COMFORT pairs each token with the preceding token of the same log, so
# MAX_SCENES subsampling leaves most tokens unpaired and their TFEC weight drops out. Smoke
# runs are for wiring, not for a comparable number.
set -euo pipefail

REPO=/data/navsim/ChainFlow-VLA
PYTHON=/data/conda/envs/chainflow-vla/bin/python
CHECKPOINT="${CHECKPOINT:-${REPO}/weights/stage_2/stage2_navtrainval_9485.ckpt}"
METRIC_CACHE="${METRIC_CACHE:-/mnt/tf-mdriver-jfs/dataset/navsim/mdriver_release/metric_cache}"
VLM_CACHE="${VLM_CACHE:-/mnt/navsimtraincache/navtest_recogdrive_vlm2B_traj_cache_first_forward}"

# The DINOv2 backbone weight in the agent config is a relative path, so the working
# directory has to be the repo root.
cd "${REPO}"
source tools/env.sh

AGENT="${AGENT:-chainflow_vla_stage2}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-navtest_stage2_epdms}"
TRAIN_TEST_SPLIT="${TRAIN_TEST_SPLIT:-navtest}"
GPUS_PER_NODE="${GPUS_PER_NODE:-$(nvidia-smi -L | wc -l)}"
OUTPUT_DIR="${OUTPUT_DIR:-${NAVSIM_EXP_ROOT}/chainflow_vla/${EXPERIMENT_NAME}/epdms}"

export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
# `python -m` puts the cwd on sys.path, which the installed navsim (pointing at
# SparseDriveV2) would otherwise shadow.
export PYTHONPATH="${REPO}${PYTHONPATH:+:${PYTHONPATH}}"

cmd=(
  "${PYTHON}"
  -m torch.distributed.run
  --standalone
  "--nproc_per_node=${GPUS_PER_NODE}"
  "${REPO}/navsim/planning/script/run_epdms_score_multi_gpu.py"
  "--config-name=default_run_epdms_score_gpu"
  "experiment_name=${EXPERIMENT_NAME}"
  "train_test_split=${TRAIN_TEST_SPLIT}"
  "metric_cache_path=${METRIC_CACHE}"
  "agent=${AGENT}"
  "agent.checkpoint_path=${CHECKPOINT}"
  "++agent.checkpoint_strict_load=true"
  "agent.config.vlm_feature_cache_path=${VLM_CACHE}"
  "output_dir=${OUTPUT_DIR}"
  # Lightning otherwise resolves devices="auto" to every visible GPU, which mismatches
  # the world size torchrun actually launched.
  "++trainer.params.devices=${GPUS_PER_NODE}"
)

if [[ -n "${MAX_SCENES:-}" ]]; then
  cmd+=( "train_test_split.scene_filter.max_scenes=${MAX_SCENES}" )
fi

if [[ -n "${EVAL_EXTRA_OVERRIDES:-}" ]]; then
  # shellcheck disable=SC2206
  extra_overrides=( ${EVAL_EXTRA_OVERRIDES} )
  cmd+=( "${extra_overrides[@]}" )
fi

mkdir -p "${OUTPUT_DIR}"

echo "[epdms] agent=${AGENT} | split=${TRAIN_TEST_SPLIT} | gpus=${GPUS_PER_NODE}"
echo "[epdms] checkpoint=${CHECKPOINT}"
echo "[epdms] metric_cache=${METRIC_CACHE}"
echo "[epdms] output=${OUTPUT_DIR}"
printf '[epdms] '
printf '%q ' "${cmd[@]}"
printf '\n'

"${cmd[@]}" 2>&1 | tee "${REPO}/exp/${EXPERIMENT_NAME}.log"
