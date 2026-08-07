#!/usr/bin/env bash
# Stage4: reward-weighted regression on the diffusion decoder, warm-started from the stage2
# 94.85 checkpoint.
#
# Stage 2 trains this decoder to reconstruct the human trajectory. Here that target is replaced
# by the decoder's own samples, weighted by the simulator score each one earns. Same denoising
# loss, different target -- which is what makes it a policy-improvement step. Everything except
# the diffusion decoder is frozen and in eval mode, including the scorer, which is still run
# under no_grad so `train/score` reports the deployed metric.
#
# Why this decoder and not the selector: tools/run_eval_ar_gap.sh on 400 navtest scenes measured
# it worth +0.028 on the deployed trajectory and +0.004 on the oracle itself, while three
# selector-side objectives lost (0.9326 / 0.9442 / 0.9460 against 0.9485). Reranking cannot move
# an oracle; this can.
#
# Run inside the rlaunch pod (needs the navsimtraincache mount):
#   bash tools/run_check_rwr_wiring.sh             # do this first, seconds, no GPU
#   MAX_STEPS=50 bash tools/run_train_rwr.sh       # smoke test, 1 epoch / 50 batches
#   bash tools/run_train_rwr.sh                    # full run, 2 epochs on navtrain
#   RWR_BETA=0.05 BASE_LR=2e-5 bash tools/run_train_rwr.sh   # sweep, see knobs below
#
# What to read, in this order. All of these are logged per step, so the smoke test already shows
# whether the objective is doing anything:
#   train/best_score           oracle of 64. The stop condition: if this falls below the score
#                              stage2 already selects (0.964 on the 400-scene diagnostic), the
#                              pool is collapsing onto something worse than what we had.
#   train/rwr_mean_score       mean of 64, 0.824 at the start. This is the term the objective is
#                              supposed to raise, and raising it lifts selection for free.
#   train/score                score of the proposal the frozen scorer picks -- the deployed
#                              metric. Can fall while the pool improves, if the scorer starts
#                              mis-ranking the new distribution. That is what stage 5 would fix.
#   train/rwr_min_pairwise_l1  closest pair among the 64, in metres. Direct collapse readout.
#   train/rwr_effective_modes  how many modes the reward weights actually supervise: 1 at
#                              rwr_beta=0 up to ties, ~7 at 0.05, 64 as it grows.
#
# Validation reports val/score and the sub-metrics but *not* the rwr terms: the eval path has no
# training branch, so val/loss is identically 0 here. val/score on held-out navtrain scenes is
# the generalisation readout, and it is the reason the split is navtrain and not navtrainval.
# Once a configuration is proven, rerun on the larger split for the final checkpoint:
#   TRAIN_TEST_SPLIT=navtrainval TRAIN_SAMPLES=103288 VAL_FRACTION=0 bash tools/run_train_rwr.sh
#
# Then evaluate on real navtest before believing anything:
#   CHECKPOINT=exp/chainflow_vla/train_rwr/<uid>/lightning_logs/version_0/checkpoints/last.ckpt \
#     AGENT=chainflow_vla_stage2 EXPERIMENT_NAME=navtest_rwr bash tools/run_eval_stage2.sh
# AGENT is the *stage2* config on purpose: this stage adds no parameters and changes only the
# training branch, so the eval path is bit-identical (check 1 of the wiring check). An untrained
# stage4 checkpoint therefore reproduces 94.85 exactly, which is the rollback guarantee.
#
# Expect roughly 2x stage2's cost per step: each step runs the 12-step DDIM sampler under
# no_grad to produce the samples the reward is computed on, then a training pass on top. The
# sampler is not optional -- the reward has to be computed on the distribution deployment sees.
set -euo pipefail

REPO=/data/navsim/ChainFlow-VLA
PYTHON=/data/conda/envs/chainflow-vla/bin/python
PRETRAIN="${PRETRAIN:-/data/navsim/ChainFlow-VLA/weights/stage_2/stage2_navtrainval_9485.ckpt}"

# RESUME_DIR=/data/navsim/ChainFlow-VLA/exp/chainflow_vla/train_rwr/08.07_14.30

VLM_CACHE=/mnt/navsimtraincache/navtrain_cache_traj_original

cd "${REPO}"
source tools/env.sh

EXPERIMENT_NAME="${EXPERIMENT_NAME:-train_rwr}"
GPUS_PER_NODE="${GPUS_PER_NODE:-$(nvidia-smi -L | wc -l)}"

# ---------------------------------------------------------------------------------------
# Defaults live in the agent config (chainflow_vla_stage4_rwr.yaml); these variables only
# exist to sweep them without editing yaml.
#
#   RWR_BETA       temperature on the reward weights, and the collapse control. 0 puts the
#                  whole gradient on the best sample of each scene: maximum improvement
#                  pressure, maximum pull towards one behaviour. Raising it flattens the
#                  weights until every mode merely regresses onto its own output, which is a
#                  fixed point that learns nothing. Read rwr_effective_modes to see where a
#                  run actually sits. Start at 0 and raise it only if the pool collapses.
#   RWR_WEIGHT     weight on the term. Every other loss weight is 0, so this only rescales the
#                  objective and interacts with BASE_LR.
#   BASE_LR        5e-5 in the config, a quarter of stage2's. The most likely knob to matter:
#                  the module is warm-started and converged, so this sets how fast the pool
#                  moves and therefore whether a 2-epoch run is readable.
#   NUM_EPOCHS     single source of truth for Lightning max_epochs and the LR schedule.
#   VAL_FRACTION   fraction of the 18179 held-out scenes to validate on each epoch. 0.1 is
#                  ~1800 scenes. Set 0 to skip validation entirely.
# ---------------------------------------------------------------------------------------
knobs=""
add_knob() { if [[ -n "$2" ]]; then knobs="${knobs} $1=$2"; fi; }
add_knob agent.loss.rwr_beta              "${RWR_BETA:-}"
add_knob agent.loss.rwr_weight            "${RWR_WEIGHT:-}"
add_knob agent.lr_args.base_lr            "${BASE_LR:-}"
add_knob agent.scheduler_args.num_epochs  "${NUM_EPOCHS:-}"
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

# Plain `ddp` crashes here at the second optimizer step with "Expected to have finished reduction
# in the prior iteration", i.e. DDP finds trainable tensors that took no part in the loss. Which
# ones is not known: every parameter-bearing module in the rwr path is called on every step, and a
# CPU reproduction of the same loss through a real DDP wrapper (1 rank, 2 ranks, with and without
# accumulation) gives all 265 diffusion-decoder tensors a gradient. What *is* ruled out is the
# failure that would matter -- the graph silently disconnecting, which would show as
# `train/rwr_loss` hitting exactly 0. Measured over 25 steps it stayed in 0.006..0.062.
#
# log_every_n_steps: Lightning's default of 50 means a short run writes no train/* scalars at all,
# which makes a smoke test unreadable.
overrides="${overrides} trainer.params.strategy=ddp_find_unused_parameters_true"
overrides="${overrides} +trainer.params.log_every_n_steps=20"

# T_max is sized in dataloader batches while the scheduler steps once per optimizer step, so
# dividing by ACCUM is what makes the cosine actually reach its floor by the last epoch.
# TRAIN_SAMPLES is what the trainer reports as "Num training samples" for the split; pass
# TRAIN_SAMPLES=103288 when switching to navtrainval.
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
AGENT=chainflow_vla_stage4_rwr \
TRAIN_TEST_SPLIT="${TRAIN_TEST_SPLIT:-navtrain}" \
TRAIN_PRETRAIN_CKPT_PATH="${PRETRAIN}" \
TRAIN_RESUME_CKPT_PATH="${RESUME_CKPT}" \
VLM_FEATURE_CACHE_PATH="${VLM_CACHE}" \
GPUS_PER_NODE="${GPUS_PER_NODE}" \
EXPERIMENT_NAME="${EXPERIMENT_NAME}" \
TRAIN_EXTRA_OVERRIDES="${overrides}" \
  bash scripts/training/train_chainflow_vla.sh \
  2>&1 | tee -a "${REPO}/exp/${EXPERIMENT_NAME}.log"
