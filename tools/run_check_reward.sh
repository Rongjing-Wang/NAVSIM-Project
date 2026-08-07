#!/usr/bin/env bash
# Reward-consistency gate: check that the training reward is the same function as the
# eval metric before wiring up RL. CPU only, no checkpoint, minutes not hours.
#
# Run inside the rlaunch pod:
#   bash tools/run_check_reward.sh
#   NUM_TOKENS=1000 bash tools/run_check_reward.sh
#
# To compare on the real model proposals instead of the synthetic arc bank, point
# PROPOSAL_DUMP at the shards run_eval_oracle.sh left behind:
#   PROPOSAL_DUMP='exp/chainflow_vla/*/eval_oracle/*/navsim1_pdm_scores/*/*_rank_predictions/rank_*.pkl' \
#     bash tools/run_check_reward.sh
set -euo pipefail

REPO=/data/navsim/ChainFlow-VLA
PYTHON=/data/conda/envs/chainflow-vla/bin/python

cd "${REPO}"
source tools/env.sh

CHAINFLOW_ENABLE_RAY=0 "${PYTHON}" tools/check_reward_consistency.py "$@" \
  2>&1 | tee "${REPO}/exp/check_reward_consistency.log"
