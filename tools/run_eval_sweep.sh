#!/usr/bin/env bash
# Evaluate every checkpoint of a finished training run on navtest, then print a
# score table so you can pick the best epoch.
#
# This is the one-shot alternative to scripts/evaluation/watch_chainflow_vla_ckpt_and_eval.sh:
# the watcher polls forever because it expects training to still be writing
# checkpoints. Once training has finished there is nothing to wait for.
#
#   bash tools/run_eval_sweep.sh                  # every epoch (~7 min each)
#   EPOCHS=20-24 bash tools/run_eval_sweep.sh     # only epochs 20..24
#   EPOCHS=0,12,24 bash tools/run_eval_sweep.sh   # explicit list
#   SUMMARY_ONLY=1 bash tools/run_eval_sweep.sh   # reprint the table, evaluate nothing
#
# Already-evaluated epochs are skipped (detected by an existing csv), so it is
# safe to re-run after an interruption.
set -euo pipefail

REPO=/data/navsim/ChainFlow-VLA
PYTHON=/data/conda/envs/chainflow-vla/bin/python
METRIC_CACHE=/mnt/tf-mdriver-jfs/dataset/navsim/mdriver_release/metric_cache

# The DINOv2 backbone weight in the agent config is a relative path, so the
# working directory has to be the repo root.
cd "${REPO}"
source tools/env.sh

STAGE="${STAGE:-1}"
TRAIN_DIR="${TRAIN_DIR:-exp/chainflow_vla/train_stage${STAGE}}"
EVAL_SAVE_NAME="${EVAL_SAVE_NAME:-eval}"
GPUS_PER_NODE="${GPUS_PER_NODE:-$(nvidia-smi -L | wc -l)}"

if [[ ! -d "${TRAIN_DIR}" ]]; then
  echo "TRAIN_DIR does not exist: ${TRAIN_DIR}" >&2
  exit 1
fi

# stage2's diffusion decoder consumes cached InternVL hidden states and raises
# without them.
if [[ "${STAGE}" == "2" && -z "${VLM_CACHE:-}" ]]; then
  echo "STAGE=2 requires VLM_CACHE=/path/to/navtest/vlm/cache" >&2
  exit 1
fi

summarize() {
  "${PYTHON}" tools/summarize_eval_sweep.py "${TRAIN_DIR}/${EVAL_SAVE_NAME}"
}

if [[ -n "${SUMMARY_ONLY:-}" ]]; then
  summarize
  exit 0
fi

# Matches the layout Lightning writes, across every run directory of this
# experiment. last.ckpt is a duplicate of the final epoch, so drop it.
mapfile -t ckpts < <(
  find "${TRAIN_DIR}" -path '*/lightning_logs/version_*/checkpoints/*.ckpt' \
    ! -name 'last.ckpt' -size +0c -print | sort
)
if (( ${#ckpts[@]} == 0 )); then
  echo "no checkpoints found under ${TRAIN_DIR}" >&2
  exit 1
fi

# EPOCHS accepts "20-24" or "0,12,24"; empty means every epoch.
epoch_selected() {
  local epoch="$1"
  [[ -z "${EPOCHS:-}" ]] && return 0
  local spec
  for spec in ${EPOCHS//,/ }; do
    if [[ "${spec}" == *-* ]]; then
      if (( epoch >= ${spec%%-*} && epoch <= ${spec##*-} )); then return 0; fi
    elif (( epoch == spec )); then
      return 0
    fi
  done
  return 1
}

selected=()
for ckpt in "${ckpts[@]}"; do
  # filename looks like: epoch-epoch=07-step-step=17214.ckpt
  epoch="$(basename "${ckpt}")"
  epoch="${epoch#epoch-epoch=}"
  epoch="${epoch%%-step*}"
  epoch=$((10#${epoch}))
  if epoch_selected "${epoch}"; then
    selected+=("${ckpt}")
  fi
done

if (( ${#selected[@]} == 0 )); then
  echo "EPOCHS='${EPOCHS:-}' matched none of the ${#ckpts[@]} checkpoints" >&2
  exit 1
fi

echo "[sweep] ${#selected[@]} checkpoint(s) to consider on ${GPUS_PER_NODE} GPU(s), ~7 min each"

done_count=0
skip_count=0
for ckpt in "${selected[@]}"; do
  # Mirror sanitize_path_component()/default_eval_output_dir() from
  # scripts/evaluation/run_chainflow_vla_pdm_score_evaluation.sh so we can tell
  # whether this checkpoint already has results.
  ckpt_name="$(basename "${ckpt}")"
  ckpt_name="${ckpt_name%.ckpt}"
  ckpt_name="${ckpt_name//=/-}"
  out_dir="${TRAIN_DIR}/${EVAL_SAVE_NAME}/${ckpt_name}"

  if compgen -G "${out_dir}/*.csv" > /dev/null; then
    echo "[sweep] skip (already evaluated): ${ckpt_name}"
    skip_count=$((skip_count + 1))
    continue
  fi

  echo "[sweep] $(date '+%H:%M:%S') evaluating ${ckpt_name}"
  PYTHON_BIN="${PYTHON}" \
  AGENT="chainflow_vla_stage${STAGE}" \
  CHECKPOINT_PATH="${ckpt}" \
  METRIC_CACHE_PATH="${METRIC_CACHE}" \
  VLM_FEATURE_CACHE_PATH="${VLM_CACHE:-}" \
  GPUS_PER_NODE="${GPUS_PER_NODE}" \
  EVAL_SAVE_NAME="${EVAL_SAVE_NAME}" \
    bash scripts/evaluation/run_chainflow_vla_pdm_score_evaluation.sh \
    >> "exp/eval_sweep_stage${STAGE}.log" 2>&1
  done_count=$((done_count + 1))
done

echo "[sweep] evaluated ${done_count}, skipped ${skip_count}; log: exp/eval_sweep_stage${STAGE}.log"
summarize
