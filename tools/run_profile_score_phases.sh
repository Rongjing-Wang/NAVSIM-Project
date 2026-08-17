#!/usr/bin/env bash
# Splits the ~800 ms a training step really spends per scored sample into its four phases.
#
# The standalone profiler said 500 ms (lzma 35 / transform 119 / simulate 78 / score 268), but the
# CPU accounting during training implies ~800 ms. That profiler re-read the same 6 metric caches
# from page cache while training touches a different token every step over JuiceFS, and it ran
# alone instead of alongside 47 other scoring processes. This measures the phases in place.
#
#   bash tools/run_profile_score_phases.sh
set -euo pipefail

REPO=/data/navsim/ChainFlow-VLA
cd "${REPO}"

MAX_STEPS="${MAX_STEPS:-60}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-profile_score_phases}"
PHASE_DIR="${REPO}/exp/${EXPERIMENT_NAME}_phases"

rm -rf "${PHASE_DIR}" "${REPO}/exp/${EXPERIMENT_NAME}.log"
mkdir -p "${PHASE_DIR}"

RESUME_DIR="" \
MAX_STEPS="${MAX_STEPS}" \
EXPERIMENT_NAME="${EXPERIMENT_NAME}" \
CHAINFLOW_SCORE_TIMING=1 \
CHAINFLOW_SCORE_PHASE_TIMING=1 \
CHAINFLOW_SCORE_PHASE_LOG="${PHASE_DIR}" \
  bash tools/run_train_stage2.sh

echo
python tools/parse_score_phases.py "${PHASE_DIR}"
echo
python tools/parse_score_balance.py "${REPO}/exp/${EXPERIMENT_NAME}.log" | tail -5
