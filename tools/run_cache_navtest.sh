#!/usr/bin/env bash
# Generate the InternVL hidden-state cache that stage2 requires, for navtest.
#
# Run inside the rlaunch pod:
#   bash tools/run_cache_navtest.sh                 # navtest, ~180 GB
#   SPLIT=navmini bash tools/run_cache_navtest.sh   # smoke test, a few GB
#   CACHE_BASE=/mnt/... bash tools/run_cache_navtest.sh   # write elsewhere
#
# ~180 GB of output (float32 hidden states, ~15 MB per token x 12146 tokens).
set -euo pipefail

REPO=/data/navsim/ChainFlow-VLA
CONDA_ENV=/data/conda/envs/chainflow-vla
VLM_MODEL=/data/navsim/ChainFlow-VLA/weights/vlm/ReCogDrive-VLM-2B
# Named after the producing VLM: a cache from a different VLM has an identical
# on-disk layout but incompatible contents, so the name is the only guard.
# Defaults to /data because the juicefs mount is ro unless the pod was launched
# with `--set-env JFS_READ_ONLY=false`.
CACHE_BASE="${CACHE_BASE:-/data/navsim/ChainFlow-VLA/exp/internvl_cache_recogdrive_vlm_2b}"

cd "${REPO}"
source tools/env.sh

# The upstream script calls bare `python3` and `torchrun`, so the env has to win
# on PATH -- otherwise a non-activated shell silently uses the base interpreter.
export PATH="${CONDA_ENV}/bin:${PATH}"

# Defeats the script's hardcoded /data/libs/cuda path, which does not exist here.
export CUDA_HOME="${CONDA_ENV}"

SPLIT="${SPLIT:-navtest}"

# Lives outside the repo, and the upstream script only creates the per-split dir.
mkdir -p "${CACHE_BASE}"

MODEL_PATH="${VLM_MODEL}" \
CACHE_PATH_BASE="${CACHE_BASE}" \
TRAIN_TEST_SPLIT="${SPLIT}" \
GPUS="${GPUS:-$(nvidia-smi -L | wc -l)}" \
OUTPUT_DIR="${REPO}/exp/internvl_cache_logs" \
  bash scripts/cache_dataset/cache_internvl_single_node.sh \
  2>&1 | tee "${REPO}/exp/cache_${SPLIT}.log"
