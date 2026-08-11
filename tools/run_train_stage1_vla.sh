#!/usr/bin/env bash
# VAR Stage 1: full-parameter SFT of InternVL3-2B on driving QA -> the VLA.
#
# Run inside the rlaunch pod:
#   bash tools/run_train_stage1_vla.sh
#   GPUS=4 bash tools/run_train_stage1_vla.sh
#   MODEL_PATH=/mnt/navsimtraincache/vlm_model/InternVL3-8B bash tools/run_train_stage1_vla.sh
#
# BLOCKED: every root/annotation in internvl_finetune.json is still a /path/to/...
# placeholder. Fill them from /mnt/recogdrive-dataset-llm/recogdrive-pretrain/
# before this can run. `llava` is absent from that mount and 5 entries additionally
# need a nuScenes image root.
#
# ReCogDrive trained this on 8 nodes x 8 GPUs (total batch 128, 3 epochs, lr 4e-5).
# A single node will need GRADIENT_ACC raised to keep the same effective batch.
set -euo pipefail

REPO=/data/navsim/VAR
CONDA_ENV=/data/conda/envs/VAR

cd "${REPO}"
source tools/env.sh

# The upstream script calls bare `python3`/`torchrun`, so the env must win on PATH.
export PATH="${CONDA_ENV}/bin:${PATH}"
export CUDA_HOME="${CONDA_ENV}"

EXPERIMENT_NAME="${EXPERIMENT_NAME:-train_stage1_vla}"

MODEL_PATH="${MODEL_PATH:-/mnt/navsimtraincache/vlm_model/InternVL3-2B}" \
OUTPUT_DIR="${OUTPUT_DIR:-${REPO}/exp/var/${EXPERIMENT_NAME}}" \
GPUS="${GPUS:-$(nvidia-smi -L | wc -l)}" \
  bash scripts/training/finetune_internvl_2B_single_node.sh \
  2>&1 | tee -a "${REPO}/exp/${EXPERIMENT_NAME}.log"
