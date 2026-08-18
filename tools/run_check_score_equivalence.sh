#!/usr/bin/env bash
# Bit-exactness gate for PDM scoring rewrites -- see tools/check_score_equivalence.py.
#
#   MODE=dump  bash tools/run_check_score_equivalence.sh   # once, defines the reference
#   MODE=check bash tools/run_check_score_equivalence.sh   # after every rewrite
#   BACKEND=torch_cuda MODE=check bash tools/run_check_score_equivalence.sh
#
# The golden here is dumped from VAR's *numpy* scorer, which already carries the CPU rewrites
# (AABB prefilter, de-Pythonized TTC/collision) -- those were gated bit-exact against the
# pre-rewrite scorer in ChainFlow-VLA, and VAR's copies are byte-identical to that gated code.
# So what this gate proves in VAR is the untested half: torch_cpu and torch_cuda against numpy,
# on VAR's own cache and env.
set -euo pipefail

REPO=/data/navsim/VAR
cd "${REPO}"
source tools/env.sh

MODE="${MODE:-check}"
BACKEND="${BACKEND:-numpy}"

/data/conda/envs/VAR/bin/python tools/check_score_equivalence.py \
  --"${MODE}" --backend "${BACKEND}" \
  --samples "${SAMPLES:-200}" --proposals "${PROPOSALS:-64}" --seed "${SEED:-0}" \
  2>&1 | tee "${REPO}/exp/check_score_equivalence_${MODE}_${BACKEND}.log"
exit "${PIPESTATUS[0]}"
