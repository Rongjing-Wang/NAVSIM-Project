#!/usr/bin/env bash
# Stage4: reward-weighted regression on the diffusion decoder, warm-started from the stage2
# 94.85 checkpoint.
#
# Stage 2 trains this decoder to reconstruct the human trajectory. Here that target is replaced
# by the decoder's own samples: each of the 64 modes draws G trajectories from its own frozen AR
# anchor and denoises towards the best-rewarded one. Same denoising loss, different target --
# which is what makes it a policy-improvement step. Everything except the diffusion decoder is
# frozen and in eval mode, including the scorer, which is still run under no_grad so `train/score`
# reports the deployed metric.
#
# Why the group is one anchor's G draws and not the 64 modes. Run 1 (08.07_14.47, 2 epochs on
# navtrain) ranked the 64 modes against each other and moved navtest by -0.0002, from 0.948468 to
# 0.948270. Each mode is conditioned on its own anchor, so ranking the modes ranks 64 different
# conditionings -- and a per-mode target cannot express "be the other conditioning". Every mode's
# target was therefore the sample it had just produced, which is a fixed point for any weighting,
# `rwr_beta` included. (Run 2, 08.08_17.23, fixed that and still moved nothing, because of the
# autocast bug described further down: 214 of the decoder's 265 tensors never got a gradient in
# either run. So the fixed-point argument is a design argument, not a measured one.)
#
# Why this decoder and not the selector: tools/run_eval_ar_gap.sh on 400 navtest scenes measured
# it worth +0.028 on the deployed trajectory and +0.004 on the oracle itself, while three
# selector-side objectives lost (0.9326 / 0.9442 / 0.9460 against 0.9485). Those three runs are
# unaffected by the autocast bug -- their checkpoints carry optimizer state for all 4 trained
# tensors. Reranking cannot move an oracle; this can.
#
# Run inside the rlaunch pod (needs the navsimtraincache mount):
#   bash tools/run_check_rwr_wiring.sh             # do this first, seconds, no GPU
#   MAX_STEPS=50 bash tools/run_train_rwr.sh       # smoke test, 1 epoch / 50 batches
#   bash tools/run_train_rwr.sh                    # full run, 2 epochs on navtrain
#   RWR_GROUP_SIZE=4 bash tools/run_train_rwr.sh   # sweep, see knobs below
#
# What to read, in this order. All of these are logged per step, so the smoke test already shows
# whether the objective is doing anything:
#   train/rwr_group_gain       how much the best of G beats the draw deployment gets, averaged
#                              over all 64 modes. This is the headroom the objective is chasing:
#                              if it is ~0 the sampler has no variance left to exploit and the
#                              knob is RWR_GROUP_SIZE, not the learning rate.
#   train/rwr_improve_frac     fraction of the 64 modes whose G draws are not all tied, i.e. that
#                              contribute any gradient at all. 0 means the term is inert.
#   train/rwr_mean_score       mean of the 64 deployed proposals, 0.857 at the start of run 1.
#                              Raising this lifts selection for free.
#   train/best_score           oracle of the deployed 64. The stop condition: if this falls below
#                              the score stage2 already selects (0.964 on the 400-scene
#                              diagnostic), the pool is collapsing onto something worse.
#   train/score                score of the proposal the frozen scorer picks -- the deployed
#                              metric. Can fall while the pool improves, if the scorer starts
#                              mis-ranking the new distribution. That is what stage 5 would fix.
#   train/rwr_min_pairwise_l1  closest pair among the deployed 64, in metres. Run 1 sat at 0.07.
#                              Direct collapse readout.
#   train/rwr_advantage        raw per-mode weight before the per-scene normalisation, so the
#                              size of the signal rather than its shape.
#   train/rwr_safe_frac        mean fraction of the 64 proposals that are safety-perfect. 0.836
#                              over the whole dumped navtest pool, so a batch far below that is a
#                              batch of narrow scenes. Diagnostic only now -- gating the objective
#                              on it lost 0.17 of val/score, because "hold this scene still" was
#                              implemented as regressing its modes onto their own draw 0, which is
#                              self-distillation on the decoder's own low-diversity samples.
#   train/rwr_select_eff_modes how many of the 64 modes the selection weighting trains, before the
#                              advantage gate. Should read RWR_SELECT_TOPK exactly at MIX=1; 64
#                              means the weighting is inert and this is the objective that scored
#                              0.9348. This is the knob's direct readout.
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
# Expect roughly 2*G times stage2's cost per step: each step runs the 12-step DDIM sampler G
# times under no_grad, hands all G*64 samples to the simulator, then does one training pass over
# the whole group. The simulator call is the dominant term and it is linear in G. At G=2 that is
# ~7 h/epoch against run 1's ~2.75 h.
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
#   RWR_GROUP_SIZE samples drawn per anchor, 2 in the config, and the knob the objective lives
#                  or dies on. It is the size of the comparison group the reward ranks, so it
#                  sets how much improvement is available per step -- read rwr_group_gain. Cost
#                  is linear in it, mostly in simulator time. Must be >= 2; the decoder raises
#                  if it is 1, because a single draw is the fixed point run 1 measured.
#   RWR_BETA       temperature over each anchor's G draws. 0 targets the best-rewarded draw
#                  (best-of-G / RAFT), which is the strongest improvement pressure available.
#                  Raising it blends the group's samples until every mode regresses onto its own
#                  average output, which learns nothing. Start at 0.
#   RWR_WEIGHT     weight on the term. Every other loss weight is 0, so this only rescales the
#                  objective and interacts with BASE_LR.
#   RWR_SELECT_TOPK / RWR_SELECT_MIX
#                  the selection weighting, 8/1.0 in the config, and the change this stage now
#                  turns on. Only the TOPK modes the frozen scorer ranks highest get gradient,
#                  because the deployed number is the score of the one proposal it selects. A rank
#                  cutoff rather than a temperature: the scorer's top-two logit gap is 0.0010 at
#                  the median over the dumped navtest pools, so any softmax is either fitting that
#                  noise or leaving 24-59 modes weighted. MIX blends towards uniform and MIX=0
#                  recovers the pure-advantage weighting that scored 0.9402 after 1 epoch and
#                  0.9348 after 2. Read rwr_select_eff_modes.
#   BASE_LR        5e-5 in the config, a quarter of stage2's. The module is warm-started and
#                  converged, so this sets how fast the pool moves and therefore whether a
#                  2-epoch run is readable.
#   NUM_EPOCHS     single source of truth for Lightning max_epochs and the LR schedule.
#   VAL_FRACTION   fraction of the 18179 held-out scenes to validate on each epoch. 0.1 is
#                  ~1800 scenes. Set 0 to skip validation entirely.
# ---------------------------------------------------------------------------------------
knobs=""
add_knob() { if [[ -n "$2" ]]; then knobs="${knobs} $1=$2"; fi; }
add_knob agent.config.rwr_group_size      "${RWR_GROUP_SIZE:-}"
add_knob agent.loss.rwr_beta              "${RWR_BETA:-}"
add_knob agent.loss.rwr_weight            "${RWR_WEIGHT:-}"
add_knob agent.loss.rwr_select_topk       "${RWR_SELECT_TOPK:-}"
add_knob agent.loss.rwr_select_mix        "${RWR_SELECT_MIX:-}"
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

# DDP runs with find_unused_parameters off on purpose, as a runtime guard. Runs 1 and 2 both
# crashed here at the second optimizer step with "Expected to have finished reduction in the prior
# iteration" and were run with ddp_find_unused_parameters_true to get past it. The unused
# parameters were real: the no_grad sampler and the training pass share one autocast region, and
# autocast caches the fp16 copy of every nn.Linear weight, so the copies made under no_grad -- no
# grad_fn -- were reused by the training pass and the gradient never reached the fp32 parameter.
# 214 of the decoder's 265 tensors were frozen in place for two full runs while `train/rwr_loss`
# sat at a healthy 0.03; only the norm and embedding tensors, which autocast does not cast, were
# training. dit.py clears the cache after sampling now, and check 7 of the wiring check asserts
# gradient coverage under autocast. Leaving DDP strict means a regression crashes instead of
# quietly training 19% of the module.
#
# log_every_n_steps: Lightning's default of 50 means a short run writes no train/* scalars at all,
# which makes a smoke test unreadable.
overrides="${overrides} trainer.params.strategy=ddp"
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
