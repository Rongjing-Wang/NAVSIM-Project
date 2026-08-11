#!/usr/bin/env bash
# VAR Stage 3: DiffGRPO post-training of the AE on top of a Stage 2 checkpoint.
#
# SKELETON -- will not launch yet. The objective lives in
# navsim/agents/chainflow_vla/losses/grpo_loss.py, which does not exist; the guard below
# refuses until it does. Without the guard this would run as a plain Stage 2 IL fit and look
# like it worked, because ChainFlowVLALoss swallows unknown kwargs through **kwargs.
#
# Once implemented, run inside the rlaunch pod:
#   STAGE2_CKPT=exp/var/train_stage2/<uid>/.../last.ckpt bash tools/run_train_stage3.sh
#   MAX_STEPS=50 ... bash tools/run_train_stage3.sh    # smoke test
#
# What it trains: DiT + PDM scorer. Frozen: the VLA (hidden states come from the cache) and
# the AR head, because the 64 proposals it emits are the group the advantage is computed
# over -- let it move and the group distribution drifts under its own objective.
#
# Reward is the true PDM score from ${NAVSIM_METRIC_CACHE_ROOT}/ipad_metric_cache, the one
# navtrain metric cache carrying pdm_progress (see tools/env.sh).
#
# Target: the 0.046 oracle gap. On navtest the 64-proposal group means 0.8243, the scorer
# picks 0.9485, the oracle pick is 0.9947.
set -euo pipefail

REPO=/data/navsim/VAR
PYTHON=/data/conda/envs/VAR/bin/python

# TODO placeholder: VAR has no Stage 2 checkpoint yet. Point this at
# exp/var/train_stage2/<uid>/lightning_logs/version_0/checkpoints/last.ckpt once the
# from-scratch Stage 2 run finishes.
STAGE2_CKPT="${STAGE2_CKPT:-/data/navsim/VAR/exp/var/train_stage2/PLACEHOLDER/lightning_logs/version_0/checkpoints/last.ckpt}"

# navtrain VLM cache, same one Stage 2 trained on -- the policy being post-trained has to see
# the same conditioning it was fit under.
VLM_CACHE=/mnt/navsimtraincache/navtrain_cache_traj_original

cd "${REPO}"
source tools/env.sh

if ! "${PYTHON}" -c "import navsim.agents.chainflow_vla.losses.grpo_loss" 2>/dev/null; then
  cat >&2 <<'EOF'
Stage 3 is a skeleton: navsim/agents/chainflow_vla/losses/grpo_loss.py does not exist.
Still to implement, all reading the `grpo` block of
navsim/planning/script/config/common/agent/chainflow_vla_stage3_grpo.yaml:
  1. per-denoising-step log-prob of a sampled residual under the DDIM sampler
  2. group-relative advantage from the metric-cache PDM reward, with quantile clipping
  3. clipped ratio objective + KL to the frozen reference policy
  4. wiring into ChainFlowVLALoss under `grpo_weight`
Refusing to launch, because this config would otherwise train a plain Stage 2 IL run.
EOF
  exit 1
fi

if [[ "${STAGE2_CKPT}" == *PLACEHOLDER* ]]; then
  echo "Set STAGE2_CKPT to a real Stage 2 checkpoint (current value is the placeholder)." >&2
  exit 1
fi

EXPERIMENT_NAME="${EXPERIMENT_NAME:-train_stage3_grpo}"
GPUS_PER_NODE="${GPUS_PER_NODE:-$(nvidia-smi -L | wc -l)}"

# base_lr is tuned for 8 GPUs x batch 6 = effective batch 48; accumulate to hold that.
ACCUM=$(( (8 + GPUS_PER_NODE - 1) / GPUS_PER_NODE ))
if (( 8 % GPUS_PER_NODE != 0 )); then
  echo "WARNING: ${GPUS_PER_NODE} GPUs does not divide 8; effective batch will be $((6 * GPUS_PER_NODE * ACCUM)) instead of 48." >&2
fi

# The reference policy is the Stage 2 weights the KL anchors to, i.e. the same checkpoint the
# run starts from. Keeping them one variable makes that impossible to desynchronise.
overrides="trainer.params.accumulate_grad_batches=${ACCUM}"
overrides="${overrides} agent.config.grpo.reference_checkpoint=${STAGE2_CKPT}"
if [[ -n "${MAX_STEPS:-}" ]]; then
  overrides="${overrides} trainer.params.limit_train_batches=${MAX_STEPS} trainer.params.max_epochs=1"
fi
if [[ -n "${TRAIN_EXTRA_OVERRIDES:-}" ]]; then
  overrides="${overrides} ${TRAIN_EXTRA_OVERRIDES}"
fi

PYTHON_BIN="${PYTHON}" \
AGENT=chainflow_vla_stage3_grpo \
TRAIN_TEST_SPLIT="${TRAIN_TEST_SPLIT:-navtrainval}" \
TRAIN_PRETRAIN_CKPT_PATH="${STAGE2_CKPT}" \
VLM_FEATURE_CACHE_PATH="${VLM_CACHE}" \
GPUS_PER_NODE="${GPUS_PER_NODE}" \
EXPERIMENT_NAME="${EXPERIMENT_NAME}" \
TRAIN_EXTRA_OVERRIDES="${overrides}" \
  bash scripts/training/train_chainflow_vla.sh \
  2>&1 | tee -a "${REPO}/exp/${EXPERIMENT_NAME}.log"
