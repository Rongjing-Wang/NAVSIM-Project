#!/usr/bin/env bash
# Render the worst-scoring navtest scenes with GT + predicted trajectories overlaid.
#
# Run inside the rlaunch pod (needs sensor_blobs on /mnt/tf-mdriver-jfs).
# CPU-only, so it does not compete with a training job for GPUs.
#
#   # stage1, official weights only, 1 scene (smoke test)
#   WORST=1 bash tools/run_viz.sh
#
#   # stage1, official weights vs. your own checkpoint
#   MY_CKPT=exp/chainflow_vla/train_stage1/08.04_09.18/lightning_logs/version_0/checkpoints/last.ckpt \
#     bash tools/run_viz.sh
#
#   # stage2 (needs the navtest VLM cache)
#   STAGE=2 VLM_CACHE=/mnt/navsimtraincache/navtest_recogdrive_vlm2B_traj_cache_first_forward \
#     bash tools/run_viz.sh
set -euo pipefail

REPO=/data/navsim/ChainFlow-VLA
PYTHON=/data/conda/envs/chainflow-vla/bin/python

# The DINOv2 backbone weight in the agent config is a relative path, so the
# working directory has to be the repo root.
cd "${REPO}"
source tools/env.sh

STAGE="${STAGE:-1}"
WORST="${WORST:-5}"
OUT_DIR="${OUT_DIR:-exp/viz/stage${STAGE}}"

case "${STAGE}" in
  1) RELEASED=weights/stage_1/stage1_navtrainval_9405.ckpt
     DEFAULT_CSV=exp/chainflow_vla/navtest_stage1/eval/stage1_navtrainval_9405/2026.08.03.14.36.54.csv ;;
  2) RELEASED=weights/stage_2/stage2_navtrainval_9485.ckpt
     DEFAULT_CSV=exp/chainflow_vla/navtest_stage2/eval/stage2_navtrainval_9485/2026.08.03.16.57.41.csv ;;
  *) echo "STAGE must be 1 or 2, got: ${STAGE}" >&2; exit 1 ;;
esac

EVAL_CSV="${EVAL_CSV:-${DEFAULT_CSV}}"
if [[ ! -f "${EVAL_CSV}" ]]; then
  echo "eval csv not found: ${EVAL_CSV} (set EVAL_CSV=/path/to/eval.csv)" >&2
  exit 1
fi

# stage2's diffusion decoder consumes cached InternVL hidden states and raises
# without them.
if [[ "${STAGE}" == "2" && -z "${VLM_CACHE:-}" ]]; then
  echo "STAGE=2 requires VLM_CACHE=/path/to/navtest/vlm/cache" >&2
  exit 1
fi

args=(--ckpt "released=${RELEASED}")
if [[ -n "${MY_CKPT:-}" ]]; then
  args+=(--ckpt "mine=${MY_CKPT}")
fi
if [[ -n "${TOKENS:-}" ]]; then
  args+=(--tokens "${TOKENS}")
fi
if [[ -n "${VLM_CACHE:-}" ]]; then
  args+=(--vlm-cache "${VLM_CACHE}")
fi

"${PYTHON}" tools/viz_agent_pred.py \
  --eval-csv "${EVAL_CSV}" \
  --worst "${WORST}" \
  --agent "chainflow_vla_stage${STAGE}" \
  --out-dir "${OUT_DIR}" \
  "${args[@]}"
