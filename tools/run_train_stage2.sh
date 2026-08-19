#!/usr/bin/env bash
# Stage2 training (adds the diffusion decoder on top of stage1 weights).
#
# Run inside the rlaunch pod (needs the navsimtraincache mount):
#   bash tools/run_train_stage2.sh                 # full run, 40 epochs on navtrainval
#   MAX_STEPS=50 bash tools/run_train_stage2.sh    # smoke test, 1 epoch / 50 batches
#   GPUS_PER_NODE=2 bash tools/run_train_stage2.sh # override GPU count
#
# To resume an interrupted run, uncomment RESUME_DIR below and point it at the run
# directory. Leave it commented out to train from epoch 0.
#
# Stage1 weights load with strict=False, so the diffusion decoder starts random
# and everything else is warm-started. Checkpoints land in exp/${EXPERIMENT_NAME}/.
set -euo pipefail

REPO=/data/navsim/VAR
PYTHON=/data/conda/envs/VAR/bin/python
# Empty by default: the AE and the DiT are trained from scratch, so the only weights Stage 2
# ever loads are the timm DINOv2 backbone and -- through the cache, not as parameters -- the
# VLA's hidden states. Nothing from ChainFlow-VLA enters a default run.
#
# The other arm of the ablation warm-starts the AR head and scorer from ChainFlow's stage1
# (a no-VLM AE, 0.9402 on navtest, no DiT inside it). That contradicts VAR's premise -- those
# weights learned to rank proposals in a world with no VLM -- so it is opt-in only:
#   PRETRAIN=/data/navsim/ChainFlow-VLA/exp/chainflow_vla/train_stage1/08.08_12.40/lightning_logs/version_0/checkpoints/last.ckpt
PRETRAIN="${PRETRAIN-}"

# Resume switch. Commented out => fresh run from epoch 0. Set to a run directory => the
# newest last.ckpt underneath it is restored in full (weights + optimizer + LR scheduler +
# epoch counter) and the remaining epochs are written back into that same directory.
#
# Either uncomment the line below, or pass it without editing the file (preferred -- bash
# reads a script incrementally, so editing this file while a run is live can corrupt it):
#   RESUME_DIR=/data/navsim/VAR/exp/var/train_stage2/<uid> bash tools/run_train_stage2.sh
#
# Because the scheduler state is restored, these must match the first launch or
# the LR curve silently jumps:
#   - GPUS_PER_NODE      (sets global batch, hence base_lr and T_max)
#   - BATCH_SIZE         (same -- global batch is batch_size x num_gpus)
#   - dataset_size, num_epochs in the agent config (sets the cosine period)
# It also finishes the original 40 epochs rather than starting 40 more.
#
# Left empty on purpose: 08.11_18.15 is the batch-48 / LR-1.73e-4 run, and resuming it under the
# batch-64 defaults below is exactly the silent LR jump this list warns about.
RESUME_DIR="${RESUME_DIR-}"

# ---- edit me: batch / validation ------------------------------------------------------
# BATCH_SIZE   per-GPU batch. LR is sqrt-scaled off global batch = BATCH_SIZE x GPUS_PER_NODE
#              against `lr_args.base_batch_size` (64), in chainflow_vla_agent.py:566 -- so 8 on
#              8 GPUs is global 64 and lands exactly on base_lr 2e-4, while the previous 6 gave
#              48 and a silently reduced 1.732e-4. The released 94.05/94.85 checkpoints were
#              trained at global 64; `accumulate_grad_batches` does NOT enter that formula, so
#              accumulation cannot substitute for a real batch here.
#              8 is +33% activation memory over 6, which already needed an A800 80GB. If it OOMs,
#              BATCH_SIZE=6 with `agent.lr_args.base_batch_size=48` buys the LR without the memory.
# VAL_BATCHES  trainer.params.limit_val_batches. 0.0 disables validation, which is the repo default
#              and the reason no best-val checkpoint has ever existed here. 1.0 is the full val
#              split: 214 of navtrain's 1192 logs, ~18% of a train epoch.
# BEST_VAL     keep a second checkpoint at the best `val/score_epoch` (the deployed PDM score, not a
#              loss). Meaningless with VAL_BATCHES=0.0, and the pre-flight below refuses that pair.
#              Worth having because adjacent epochs of one run differ by 0.3-0.5 on navtest and
#              `last.ckpt` collects none of it -- the released Stage 1 ckpt is the author's epoch 21
#              of 25, picked at val/score_epoch 0.9583.
BATCH_SIZE="${BATCH_SIZE:-8}"
VAL_BATCHES_EXPLICIT="${VAL_BATCHES+set}"
VAL_BATCHES="${VAL_BATCHES:-1.0}"
BEST_VAL="${BEST_VAL:-true}"
# --------------------------------------------------------------------------------------

# navtrain VLM cache: 1192 logs matching the navtrain split, leaves hold
# last_hidden_state [2800, 1536]. The similarly named
# navtrain_recogdrive_vlm2B_cache_first_forward is an abandoned partial run.
VLM_CACHE=/mnt/navsimtraincache/navtrain_cache_traj_original

# The DINOv2 backbone weight in the agent config is a relative path, so the
# working directory has to be the repo root.
cd "${REPO}"
source tools/env.sh

EXPERIMENT_NAME="${EXPERIMENT_NAME:-train_stage2}"
GPUS_PER_NODE="$(resolve_gpu_count)"

# output_dir is ${NAVSIM_EXP_ROOT}/var/<experiment_name>/<experiment_uid>,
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
  echo "[mode] fresh run from epoch 0, AE+DiT from scratch${PRETRAIN:+, warm start from ${PRETRAIN}}"
fi

# Fewer GPUs means fewer samples per optimizer step, which silently changes the recipe, so
# accumulate gradients to get the sample count back. Note this restores the *sample count* only:
# the LR formula reads batch_size x num_gpus and ignores accumulation, so on fewer GPUs the LR
# still drops. Use the full 8 for a run whose number is meant to be comparable.
ACCUM=$(( (8 + GPUS_PER_NODE - 1) / GPUS_PER_NODE ))
if (( 8 % GPUS_PER_NODE != 0 )); then
  echo "WARNING: ${GPUS_PER_NODE} GPUs does not divide 8; effective batch will be $((BATCH_SIZE * GPUS_PER_NODE * ACCUM)) instead of $((BATCH_SIZE * 8))." >&2
fi

if [[ "${BEST_VAL}" == "true" ]] && [[ "${VAL_BATCHES}" == "0.0" || "${VAL_BATCHES}" == "0" ]]; then
  echo "BEST_VAL=true with VAL_BATCHES=${VAL_BATCHES}: the val loop would never run, and the" >&2
  echo "monitor would look for a val/score_epoch that nothing logs." >&2
  exit 1
fi

overrides="trainer.params.accumulate_grad_batches=${ACCUM}"
overrides="${overrides} dataloader.params.batch_size=${BATCH_SIZE}"
overrides="${overrides} trainer.params.limit_val_batches=${VAL_BATCHES}"
overrides="${overrides} agent.best_val_checkpoint=${BEST_VAL}"
if [[ -n "${resume_uid}" ]]; then
  overrides="${overrides} experiment_uid=${resume_uid}"
else
  # With PRETRAIN empty, run_training_full.py's auto_resume globs every sibling run of this
  # experiment_name and silently restores the newest checkpoint it finds -- a relaunch meant
  # as epoch 0 would instead continue an unrelated run. RESUME_DIR is the only way to resume.
  overrides="${overrides} auto_resume=false"
fi
if [[ -n "${MAX_STEPS:-}" ]]; then
  overrides="${overrides} trainer.params.limit_train_batches=${MAX_STEPS}"
  # A smoke run's val loop is NOT shortened by MAX_STEPS: limit_val_batches is separate, so a
  # 50-step smoke would still sit through all ~388 val batches. Cap it too, unless the caller
  # named a value -- 5 batches is enough to prove the val loop and the best-val checkpoint fire.
  if [[ -z "${VAL_BATCHES_EXPLICIT}" && "${BEST_VAL}" == "true" ]]; then
    VAL_BATCHES=5
    overrides="${overrides} trainer.params.limit_val_batches=${VAL_BATCHES}"
  fi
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

# The recipe in one line, because global batch and LR are derived rather than written anywhere.
global_batch=$(( BATCH_SIZE * GPUS_PER_NODE ))
lr=$(awk "BEGIN{printf \"%.4g\", 2e-4*sqrt(${global_batch}/64.0)}")
echo "[stage2] global batch = ${BATCH_SIZE} x ${GPUS_PER_NODE} = ${global_batch} -> LR ${lr} (base 2e-4 @ 64, sqrt-scaled)"
if (( global_batch != 64 )); then
  echo "[stage2] NOTE global batch is not 64, so LR ${lr} is not the 2e-4 the released 94.05 ckpt used." >&2
  echo "[stage2]      accumulate_grad_batches restores the sample count but never the LR. To hold 2e-4" >&2
  echo "[stage2]      at this batch, add TRAIN_EXTRA_OVERRIDES=agent.lr_args.base_batch_size=${global_batch}." >&2
fi
echo "[stage2] validation    = limit_val_batches ${VAL_BATCHES}, best_val_checkpoint ${BEST_VAL}"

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
