#!/usr/bin/env bash
# Stage3: RL on the selector, warm-started from the stage2 94.85 checkpoint.
#
# The generator is frozen. The only thing trained is a 264k-parameter head that adds a
# correction of at most +/-0.05 to the selection logit, rewarded by the simulator score of
# each of the 64 proposals -- the same function eval reports, as verified by
# tools/run_check_reward.sh.
#
# Run inside the rlaunch pod (needs the navsimtraincache mount):
#   bash tools/run_check_rl_wiring.sh              # do this first, seconds, no GPU
#   MAX_STEPS=50 bash tools/run_train_rl.sh        # smoke test, 1 epoch / 50 batches
#   bash tools/run_train_rl.sh                     # full run, 4 epochs on navtrain
#   GPUS_PER_NODE=2 bash tools/run_train_rl.sh     # override GPU count
#   RESIDUAL_BOUND=0.02 BASE_LR=1e-3 bash tools/run_train_rl.sh   # sweep, see knobs below
#
# The default split is navtrain, not navtrainval, so that the 18179 val scenes stay held out
# and each epoch reports whether the objective generalises. VAL_FRACTION controls how much of
# them is used; val/lost_score is the selection gap this stage exists to close, and val/ttc
# against val/progress is the trade the previous run lost on. Once a configuration is proven,
# rerun it on the larger split for the final checkpoint:
#   TRAIN_TEST_SPLIT=navtrainval TRAIN_SAMPLES=103288 VAL_FRACTION=0 bash tools/run_train_rl.sh
# navtrainval contains navtrain, so it cannot be used to judge generalisation.
#
# Then evaluate on real navtest before believing anything:
#   CHECKPOINT=exp/chainflow_vla/train_rl/<uid>/lightning_logs/version_0/checkpoints/last.ckpt \
#     AGENT=chainflow_vla_stage3_rl EXPERIMENT_NAME=navtest_rl bash tools/run_eval_stage2.sh
# AGENT must be the stage3 config or the residual head is neither built nor loaded, and the
# eval silently reproduces stage2. RESIDUAL_BOUND is part of the model, not of training, so
# if you override it here you must pass the same value to eval.
#
# Expect this to be slower per step than stage2 despite training 0.7% of the parameters:
# the frozen model runs in eval mode, so proposals come from the 12-step DDIM sampler
# rather than stage2's single-step reconstruction. That is deliberate -- the scorer has to
# rank the proposals it will actually be given at eval.
set -euo pipefail

REPO=/data/navsim/ChainFlow-VLA
PYTHON=/data/conda/envs/chainflow-vla/bin/python
PRETRAIN="${PRETRAIN:-/data/navsim/ChainFlow-VLA/weights/stage_2/stage2_navtrainval_9485.ckpt}"

# RESUME_DIR=/data/navsim/ChainFlow-VLA/exp/chainflow_vla/train_rl/08.05_14.30

VLM_CACHE=/mnt/navsimtraincache/navtrain_cache_traj_original

cd "${REPO}"
source tools/env.sh

EXPERIMENT_NAME="${EXPERIMENT_NAME:-train_rl}"
GPUS_PER_NODE="${GPUS_PER_NODE:-$(nvidia-smi -L | wc -l)}"

# ---------------------------------------------------------------------------------------
# The hyperparameters that define the RL stage. Defaults live in the agent config
# (navsim/planning/script/config/common/agent/chainflow_vla_stage3_rl.yaml) so that eval
# reads the same values; these variables only exist to sweep them without editing yaml.
#
# There is deliberately no KL coefficient: with residual-only training the divergence from
# stage2 is structurally capped by RESIDUAL_BOUND, so an explicit beta*KL term would be
# redundant. Adding one back is a design change, not a missing flag.
#
#   RESIDUAL_BOUND   cap on |correction| to the selection logit. Measured on full navtest:
#                    0.05 makes 75% of the 0.046 oracle gap reachable, 0.02 makes 60%,
#                    0.15 makes 88%. Also the only thing bounding the downside.
#   RL_WEIGHT        weight on the reward term. Every other loss weight is 0 in the config,
#                    so this just rescales the whole objective and interacts with BASE_LR.
#   RL_MARGIN        how far a good proposal must beat the best not-good one, on the logit.
#   RL_TIE_BAND      reward window that counts as "as good as the oracle".
#   RL_REACH_FRAC    only attempt swaps needing this fraction of the available 2*bound of
#                    movement. 1.0 admits pairs that can only swap with tanh pinned.
#   RL_ANCHOR        weight pulling the correction to zero where the hinge is silent. The
#                    most likely thing to need sweeping: too high and no swap happens, too
#                    low and the correction drifts on scenes it knows nothing about.
#   RL_SAFETY_GUARD  true/false. Refuse swaps that regress noc, dac or ttc against the
#                    proposal the frozen scorer picks on its own. false reproduces run 2,
#                    which took +0.003 progress for -0.007 ttc and lost 0.0043 PDMS.
#                    Watch rl_eligible_frac: if the guard empties the candidate set the term
#                    goes silent instead of learning the wrong thing.
#   VAL_FRACTION     fraction of the 18179 held-out scenes to validate on each epoch.
#                    0.1 is ~1800 scenes, ~4 min. Set 0 to skip validation entirely.
#   NUM_EPOCHS       single source of truth for Lightning max_epochs and the LR schedule.
#   BASE_LR          inherited default 2e-4 was tuned for the full model; this stage trains
#                    a 264k-parameter head, so it is the most likely thing to need changing.
# ---------------------------------------------------------------------------------------
knobs=""
add_knob() { if [[ -n "$2" ]]; then knobs="${knobs} $1=$2"; fi; }
add_knob agent.config.rl_residual_bound   "${RESIDUAL_BOUND:-}"
add_knob agent.loss.rl_weight             "${RL_WEIGHT:-}"
add_knob agent.loss.rl_margin             "${RL_MARGIN:-}"
add_knob agent.loss.rl_tie_band           "${RL_TIE_BAND:-}"
add_knob agent.loss.rl_reach_fraction     "${RL_REACH_FRAC:-}"
add_knob agent.loss.rl_anchor_weight      "${RL_ANCHOR:-}"
add_knob agent.loss.rl_safety_guard       "${RL_SAFETY_GUARD:-}"
add_knob agent.scheduler_args.num_epochs  "${NUM_EPOCHS:-}"
add_knob agent.lr_args.base_lr            "${BASE_LR:-}"
add_knob trainer.params.limit_val_batches "${VAL_FRACTION:-0.1}"

resume_uid=""
RESUME_CKPT=""
if [[ -n "${RESUME_DIR:-}" ]]; then
  RESUME_DIR="${RESUME_DIR%/}"
  if [[ ! -d "${RESUME_DIR}" ]]; then
    echo "RESUME_DIR does not exist: ${RESUME_DIR}" >&2
    exit 1
  fi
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
  PRETRAIN=""
else
  echo "[mode] fresh run from epoch 0, warm start from ${PRETRAIN}"
  if [[ ! -f "${PRETRAIN}" ]]; then
    echo "PRETRAIN checkpoint not found: ${PRETRAIN}" >&2
    exit 1
  fi
fi

# Same reasoning as stage2: base_lr was tuned for an effective batch of 48, so accumulate
# back up to it when fewer GPUs are available.
ACCUM=$(( (8 + GPUS_PER_NODE - 1) / GPUS_PER_NODE ))
if (( 8 % GPUS_PER_NODE != 0 )); then
  echo "WARNING: ${GPUS_PER_NODE} GPUs does not divide 8; effective batch will be $((6 * GPUS_PER_NODE * ACCUM)) instead of 48." >&2
fi

overrides="trainer.params.accumulate_grad_batches=${ACCUM}${knobs}"

# The LR schedule is sized as T_max = ceil(dataset_size / (batch * gpus)) * num_epochs,
# which counts *dataloader* batches, while the scheduler runs on interval=step and is
# therefore stepped once per *optimizer* step -- ACCUM times less often. Left alone with
# ACCUM=2 that overestimates T_max by 2x: warmup (10% of T_max) eats two thirds of the
# first epoch and the cosine only gets ~56% of the way down, leaving the last checkpoint
# at half the peak LR. Dividing by ACCUM makes T_max the real number of optimizer steps.
# TRAIN_SAMPLES is what the trainer reports as "Num training samples" for the split; the
# config's 85000 predates this and is for navtrain, so pass TRAIN_SAMPLES=103288 when
# switching to navtrainval.
if [[ -z "${DATASET_SIZE:-}" ]]; then
  TRAIN_SAMPLES="${TRAIN_SAMPLES:-85109}"
  DATASET_SIZE=$(( TRAIN_SAMPLES / ACCUM ))
fi
overrides="${overrides} agent.scheduler_args.dataset_size=${DATASET_SIZE}"
if [[ -n "${resume_uid}" ]]; then
  overrides="${overrides} experiment_uid=${resume_uid}"
fi
if [[ -n "${MAX_STEPS:-}" ]]; then
  overrides="${overrides} trainer.params.limit_train_batches=${MAX_STEPS}"
  if [[ -z "${RESUME_CKPT}" ]]; then
    overrides="${overrides} trainer.params.max_epochs=1"
  fi
fi
if [[ -n "${TRAIN_EXTRA_OVERRIDES:-}" ]]; then
  overrides="${overrides} ${TRAIN_EXTRA_OVERRIDES}"
fi

PYTHON_BIN="${PYTHON}" \
AGENT=chainflow_vla_stage3_rl \
TRAIN_TEST_SPLIT="${TRAIN_TEST_SPLIT:-navtrain}" \
TRAIN_PRETRAIN_CKPT_PATH="${PRETRAIN}" \
TRAIN_RESUME_CKPT_PATH="${RESUME_CKPT}" \
VLM_FEATURE_CACHE_PATH="${VLM_CACHE}" \
GPUS_PER_NODE="${GPUS_PER_NODE}" \
EXPERIMENT_NAME="${EXPERIMENT_NAME}" \
TRAIN_EXTRA_OVERRIDES="${overrides}" \
  bash scripts/training/train_chainflow_vla.sh \
  2>&1 | tee -a "${REPO}/exp/${EXPERIMENT_NAME}.log"
