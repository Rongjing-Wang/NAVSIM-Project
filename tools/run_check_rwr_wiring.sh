#!/usr/bin/env bash
# Wiring check for the stage4 reward-weighted-regression stage: that the eval path is unchanged,
# that each anchor's G draws are distinct and draw 0 is the deployment one, that the reward stays
# attached to the sample that earned it through the single flattened simulator call, that the
# weights are non-negative and vanish where nothing can be won, what stays frozen, and that
# optimising the objective moves the rewarded mode towards the rewarded draw. CPU only, seconds,
# no data or checkpoint.
#
#   bash tools/run_check_rwr_wiring.sh
set -euo pipefail

REPO=/data/navsim/ChainFlow-VLA
PYTHON=/data/conda/envs/chainflow-vla/bin/python

cd "${REPO}"
source tools/env.sh

CHAINFLOW_ENABLE_RAY=0 CUDA_VISIBLE_DEVICES="" PYTHONPATH="${REPO}/tools:${PYTHONPATH:-}" \
  "${PYTHON}" tools/check_rwr_wiring.py "$@" \
  2>&1 | tee "${REPO}/exp/check_rwr_wiring.log"
