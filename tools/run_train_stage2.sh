#!/usr/bin/env bash
# Stage2 training (adds the diffusion decoder on top of stage1 weights).
#
# Run inside the rlaunch pod (needs the navsimtraincache mount):
#   bash tools/run_train_stage2.sh                 # full run, 40 epochs on navtrainval
#   MAX_STEPS=50 bash tools/run_train_stage2.sh    # smoke test, 1 epoch / 50 batches
#   GPUS_PER_NODE=2 bash tools/run_train_stage2.sh # override GPU count
#
# Scoring runs on the GPU by default. Set CHAINFLOW_SCORE_BACKEND=ray to fall back to
# the shapely/Ray path, which is ~0.65 s/step slower and produces bit-identical scores.
#
# To resume an interrupted run, uncomment RESUME_DIR below and point it at the run
# directory. Leave it commented out to train from epoch 0.
#
# Stage1 weights load with strict=False, so the diffusion decoder starts random
# and everything else is warm-started. Checkpoints land in exp/${EXPERIMENT_NAME}/.
set -euo pipefail

REPO=/data/navsim/ChainFlow-VLA
PYTHON=/data/conda/envs/chainflow-vla/bin/python
PRETRAIN=/data/navsim/ChainFlow-VLA/weights/stage_1/stage1_navtrainval_9405.ckpt

# Resume switch. Commented out => fresh run from epoch 0, warm-started from
# PRETRAIN. Set to a run directory => the newest last.ckpt underneath it is
# restored in full (weights + optimizer + LR scheduler + epoch counter) and the
# remaining epochs are written back into that same directory.
#
# Because the scheduler state is restored, these must match the first launch or
# the LR curve silently jumps:
#   - GPUS_PER_NODE      (sets global batch, hence base_lr and T_max)
#   - dataset_size, num_epochs in the agent config (sets the cosine period)
# It also finishes the original 40 epochs rather than starting 40 more.
#
# RESUME_DIR="${RESUME_DIR-/data/navsim/ChainFlow-VLA/exp/chainflow_vla/train_stage2/08.10_09.44}"

# navtrain VLM cache: 1192 logs matching the navtrain split, leaves hold
# last_hidden_state [2800, 1536]. The similarly named
# navtrain_recogdrive_vlm2B_cache_first_forward is an abandoned partial run.
VLM_CACHE=/mnt/navsimtraincache/navtrain_cache_traj_original

# The DINOv2 backbone weight in the agent config is a relative path, so the
# working directory has to be the repo root.
cd "${REPO}"
source tools/env.sh

EXPERIMENT_NAME="${EXPERIMENT_NAME:-train_stage2}"
GPUS_PER_NODE="${GPUS_PER_NODE:-$(nvidia-smi -L | wc -l)}"

# output_dir is ${NAVSIM_EXP_ROOT}/chainflow_vla/<experiment_name>/<experiment_uid>,
# and experiment_uid defaults to ${now:%m.%d_%H.%M} -- a fresh directory per
# launch. Pinning it back onto the run being resumed is what makes the new
# checkpoints join the old ones. Both halves are read off RESUME_DIR, so the one
# path is enough.
resume_uid=""
RESUME_CKPT=""
if [[ -n "${RESUME_DIR:-}" ]]; then
  RESUME_DIR="${RESUME_DIR%/}"
  if [[ ! -d "${RESUME_DIR}" ]]; then
    echo "RESUME_DIR does not exist: ${RESUME_DIR}" >&2
    exit 1
  fi
  # A resumed run logs to lightning_logs/version_1, so take the newest last.ckpt
  # rather than assuming version_0.
  RESUME_CKPT="$(
    find "${RESUME_DIR}" -path '*/lightning_logs/version_*/checkpoints/last.ckpt' \
      -size +0c -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2-
  )"
  if [[ -z "${RESUME_CKPT}" ]]; then
    echo "no non-empty last.ckpt under ${RESUME_DIR}" >&2
    exit 1
  fi
  EXPERIMENT_NAME="$(basename "$(dirname "${RESUME_DIR}")")"
  resume_uid="$(basename "${RESUME_DIR}")"
  echo "[mode] resume experiment=${EXPERIMENT_NAME} uid=${resume_uid}"
  echo "[mode] restoring ${RESUME_CKPT}"
else
  echo "[mode] fresh run from epoch 0, warm start from ${PRETRAIN}"
fi

# base_lr 2e-4 was tuned for 8 GPUs x batch 6 = effective batch 48. Fewer GPUs
# means fewer samples per optimizer step, which silently changes the recipe, so
# accumulate gradients to get back to 48.
ACCUM=$(( (8 + GPUS_PER_NODE - 1) / GPUS_PER_NODE ))
if (( 8 % GPUS_PER_NODE != 0 )); then
  echo "WARNING: ${GPUS_PER_NODE} GPUs does not divide 8; effective batch will be $((6 * GPUS_PER_NODE * ACCUM)) instead of 48." >&2
fi

overrides="trainer.params.accumulate_grad_batches=${ACCUM}"
if [[ -n "${resume_uid}" ]]; then
  overrides="${overrides} experiment_uid=${resume_uid}"
fi
if [[ -n "${MAX_STEPS:-}" ]]; then
  overrides="${overrides} trainer.params.limit_train_batches=${MAX_STEPS}"
  # max_epochs=1 would make a resume past epoch 1 exit before training anything,
  # so only shorten the schedule when starting from scratch.
  if [[ -z "${RESUME_CKPT}" ]]; then
    overrides="${overrides} trainer.params.max_epochs=1"
  fi
fi
# Caller extras go last, and hydra lets the last value for a key win, so
# TRAIN_EXTRA_OVERRIDES can also correct anything set above.
if [[ -n "${TRAIN_EXTRA_OVERRIDES:-}" ]]; then
  overrides="${overrides} ${TRAIN_EXTRA_OVERRIDES}"
fi

# The inner script's resume branch already forces agent.checkpoint_path=null, but
# clearing PRETRAIN keeps that intent visible in the command it logs. A resume
# restores the whole model from the Lightning ckpt, so the stage1 warm start only
# applies to a fresh run.
if [[ -n "${RESUME_CKPT}" ]]; then
  PRETRAIN=""
fi

PYTHON_BIN="${PYTHON}" \
AGENT=chainflow_vla_stage2 \
CHAINFLOW_SCORE_BACKEND="${CHAINFLOW_SCORE_BACKEND:-torch_cuda}" \
TRAIN_TEST_SPLIT="${TRAIN_TEST_SPLIT:-navtrainval}" \
TRAIN_PRETRAIN_CKPT_PATH="${PRETRAIN}" \
TRAIN_RESUME_CKPT_PATH="${RESUME_CKPT}" \
VLM_FEATURE_CACHE_PATH="${VLM_CACHE}" \
GPUS_PER_NODE="${GPUS_PER_NODE}" \
EXPERIMENT_NAME="${EXPERIMENT_NAME}" \
TRAIN_EXTRA_OVERRIDES="${overrides}" \
  bash scripts/training/train_chainflow_vla.sh \
  2>&1 | tee -a "${REPO}/exp/${EXPERIMENT_NAME}.log"
