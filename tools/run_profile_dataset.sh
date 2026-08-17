#!/usr/bin/env bash
# Splits the stage2 per-sample dataloader cost into its phases, to decide whether the
# 2.57 s/step baseline is bound by the dataloader or by the GPU.
#
# Stage2 trains with cache_path=null, so every sample re-runs the scene load and re-decodes
# 4 full-resolution cameras into a 37 MB fp32 tensor -- on every one of the 40 epochs. This
# measures what that actually costs, single-process, so it can be compared against the
# per-worker budget.
#
#   bash tools/run_profile_dataset.sh                 # 24 samples
#   bash tools/run_profile_dataset.sh --samples 64    # tighter percentiles
#
# Pair it with a GPU utilisation trace during a real run; if utilisation sits near 95% the
# run is compute-bound and no dataloader work will help:
#   nvidia-smi --query-gpu=utilization.gpu --format=csv -l 1
set -euo pipefail

REPO=/data/navsim/ChainFlow-VLA
PYTHON=/data/conda/envs/chainflow-vla/bin/python

cd "${REPO}"
source tools/env.sh

# Ray off and no GPU: this only exercises the CPU-side dataset path, and building the agent
# would otherwise spin up ray workers and move the ViT onto a device for no reason.
CHAINFLOW_ENABLE_RAY=0 CUDA_VISIBLE_DEVICES="" \
  "${PYTHON}" tools/profile_dataset_sample.py "$@" \
  2>&1 | tee "${REPO}/exp/profile_dataset.log"
