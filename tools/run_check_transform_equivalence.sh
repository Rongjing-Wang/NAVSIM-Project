#!/usr/bin/env bash
# Asserts the batched transform is bit-identical -- see tools/check_transform_equivalence.py.
#
#   bash tools/run_check_transform_equivalence.sh
set -euo pipefail

REPO=/data/navsim/ChainFlow-VLA
cd "${REPO}"
source tools/env.sh

LOG="${REPO}/exp/check_transform_equivalence.log"
echo "PENDING $(date)" > "${LOG}"

/data/conda/envs/chainflow-vla/bin/python tools/check_transform_equivalence.py \
  --samples "${SAMPLES:-16}" --proposals "${PROPOSALS:-64}" \
  2>&1 | tee "${LOG}"
exit "${PIPESTATUS[0]}"
