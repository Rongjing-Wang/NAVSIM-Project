#!/usr/bin/env bash
# Wiring check for the RL selector stage: zero-init identity, the residual bound, what
# stays frozen, and whether the reward gradient moves the argmax. CPU only, seconds.
#
#   bash tools/run_check_rl_wiring.sh
set -euo pipefail

REPO=/data/navsim/ChainFlow-VLA
PYTHON=/data/conda/envs/chainflow-vla/bin/python

cd "${REPO}"
source tools/env.sh

CHAINFLOW_ENABLE_RAY=0 CUDA_VISIBLE_DEVICES="" "${PYTHON}" tools/check_rl_wiring.py "$@" \
  2>&1 | tee "${REPO}/exp/check_rl_wiring.log"
