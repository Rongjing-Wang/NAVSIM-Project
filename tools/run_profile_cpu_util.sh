#!/usr/bin/env bash
# Decides whether PDM scoring is CPU-starved or CPU-limited, by sampling what the pod actually
# consumes while training.
#
# Scoring does 24 CPU-s of work per step (8 ranks x 6 samples x 500 ms) and finishes in ~1.0 s,
# so the pod is delivering only ~24 cores. If the cgroup quota is 72, two thirds are being wasted
# and more Ray tasks per rank would be the single biggest win. If the quota is near 24, scoring is
# already at the hardware limit and only overlapping it with the GPU or cutting the work helps.
#
#   bash tools/run_profile_cpu_util.sh
set -euo pipefail

REPO=/data/navsim/ChainFlow-VLA
cd "${REPO}"

MAX_STEPS="${MAX_STEPS:-60}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-profile_cpu_util}"
TRACE="${REPO}/exp/${EXPERIMENT_NAME}_cpu.log"
mkdir -p "${REPO}/exp"
rm -f "${REPO}/exp/${EXPERIMENT_NAME}.log"

python tools/sample_cpu_util.py --interval 2 --duration 3000 >"${TRACE}" 2>&1 &
SAMPLER_PID=$!
trap 'kill "${SAMPLER_PID}" 2>/dev/null || true' EXIT

TRAIN_RC=0
RESUME_DIR="" \
MAX_STEPS="${MAX_STEPS}" \
EXPERIMENT_NAME="${EXPERIMENT_NAME}" \
CHAINFLOW_SCORE_TIMING=1 \
  bash tools/run_train_stage2.sh || TRAIN_RC=$?

kill "${SAMPLER_PID}" 2>/dev/null || true
trap - EXIT
sleep 1

echo
# A crashed run idles at 0 cores, which reads exactly like a starved one. Refuse to conclude.
if (( TRAIN_RC != 0 )); then
  echo "[profile] training exited ${TRAIN_RC}. NO CONCLUSION -- a dead run samples as 0 cores."
  echo "[profile] Trace kept at ${TRACE}."
  exit "${TRAIN_RC}"
fi

head -1 "${TRACE}"
echo "[profile] cores in use during the run (steady state, skipping startup):"
tail -n +3 "${TRACE}" | tail -40
python tools/parse_score_balance.py "${REPO}/exp/${EXPERIMENT_NAME}.log"
