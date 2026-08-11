#!/usr/bin/env bash
# Stage 1.5: freeze the Stage 1 VLA and dump its last_hidden_state for every
# scene, so Stage 2 reads files instead of running the VLM 40 times per sample.
#
# Run inside the rlaunch pod:
#   SPLIT=navmini bash tools/run_cache_stage15.sh   # smoke test, a few GB
#   SPLIT=navtest bash tools/run_cache_stage15.sh   # ~180 GB
#   SPLIT=navtrain bash tools/run_cache_stage15.sh  # ~863 GB
#   VLM_MODEL=<your stage1 ckpt> SPLIT=navtrain bash tools/run_cache_stage15.sh
#
# Only needed once you train your own VLA. ReCogDrive's released caches already
# exist for RecogDrive-VLM-2B-original:
#   /mnt/navsimtraincache/navtrain_cache_traj_original
#   /mnt/navsimtraincache/navtest_recogdrive_vlm2B_traj_cache_first_forward
#
# A cache is only valid for the exact VLM plus prompt/cam_type/patch settings that
# produced it -- change any of those and every downstream Stage 2 run is invalid.
set -euo pipefail

REPO=/data/navsim/VAR
CONDA_ENV=/data/conda/envs/VAR
VLM_MODEL="${VLM_MODEL:-/mnt/navsimtraincache/vlm_model/RecogDrive-VLM-2B-original}"
# Named after the producing VLM: a cache from a different VLM has an identical
# on-disk layout but incompatible contents, so the name is the only guard.
# Defaults to /data because the juicefs mount is ro unless the pod was launched
# with `--set-env JFS_READ_ONLY=false`.
CACHE_BASE="${CACHE_BASE:-/data/navsim/VAR/exp/var/cache_stage15}"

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
