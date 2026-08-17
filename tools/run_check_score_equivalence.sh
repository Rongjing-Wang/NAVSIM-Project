#!/usr/bin/env bash
# Bit-exactness gate for PDM scoring rewrites -- see tools/check_score_equivalence.py.
#
#   MODE=dump  bash tools/run_check_score_equivalence.sh   # once, on the unmodified scorer
#   MODE=check bash tools/run_check_score_equivalence.sh   # after every rewrite
#   BACKEND=torch_cuda MODE=check bash tools/run_check_score_equivalence.sh
set -euo pipefail

REPO=/data/navsim/ChainFlow-VLA
cd "${REPO}"
source tools/env.sh

MODE="${MODE:-check}"
BACKEND="${BACKEND:-numpy}"

/data/conda/envs/chainflow-vla/bin/python tools/check_score_equivalence.py \
  --"${MODE}" --backend "${BACKEND}" \
  --samples "${SAMPLES:-200}" --proposals "${PROPOSALS:-64}" --seed "${SEED:-0}" \
  2>&1 | tee "${REPO}/exp/check_score_equivalence_${MODE}_${BACKEND}.log"
exit "${PIPESTATUS[0]}"
