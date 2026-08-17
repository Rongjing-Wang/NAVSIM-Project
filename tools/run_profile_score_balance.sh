#!/usr/bin/env bash
# Measures how unbalanced PDM scoring is across the 8 ranks, which decides whether replacing the
# 8 isolated Ray instances with one shared cluster is worth doing.
#
# The step waits for the slowest rank (DDP), and each rank waits for the slowest of its 6 samples,
# where score_proposals alone is p50 253 ms / p90 427 ms. If the per-step max across ranks is far
# above the per-step mean, one load-balanced cluster recovers that gap exactly, with no change to
# what is computed. If they are close, the only gain left is the idle cores (48 used of 72).
#
#   bash tools/run_profile_score_balance.sh
set -euo pipefail

REPO=/data/navsim/ChainFlow-VLA
cd "${REPO}"

MAX_STEPS="${MAX_STEPS:-60}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-profile_score_balance}"

# run_train_stage2.sh appends with `tee -a`, so an old log would be parsed alongside this run.
rm -f "${REPO}/exp/${EXPERIMENT_NAME}.log"

# RESUME_DIR="" forces a fresh run: a resumed one writes into the real run's directory and
# measures ~4% faster, so its timings are not comparable to the baseline.
RESUME_DIR="" \
MAX_STEPS="${MAX_STEPS}" \
EXPERIMENT_NAME="${EXPERIMENT_NAME}" \
CHAINFLOW_SCORE_TIMING=1 \
  bash tools/run_train_stage2.sh

echo
python tools/parse_score_balance.py "${REPO}/exp/${EXPERIMENT_NAME}.log"
