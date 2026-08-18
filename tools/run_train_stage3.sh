#!/usr/bin/env bash
# VAR Stage 3: DiffGRPO post-training of the AE on top of a Stage 2 checkpoint.
#
# Run inside the rlaunch pod:
#   MAX_STEPS=50 bash tools/run_train_stage3.sh    # smoke test
#   bash tools/run_train_stage3.sh                 # full run, 4 epochs on navtrainval
#
# What it trains: DiT + PDM scorer. Frozen: the VLA (hidden states come from the cache) and
# the AR head, because the 64 proposals it emits are the group the advantage is computed
# over -- let it move and the group distribution drifts under its own objective.
#
# One step is K=8 draws of the same 64 anchors, so the DDIM rollout costs ~8x Stage 2's and
# the frozen scorer runs K times. Budget ~4 s/step against Stage 2's 1.3, i.e. ~2 h/epoch on
# 8 GPUs. `agent.config.grpo.group_size` is the knob if that is too slow.
#
# Reward is the true PDM score from ${NAVSIM_METRIC_CACHE_ROOT}/ipad_metric_cache, the one
# navtrain metric cache carrying pdm_progress (see tools/env.sh), evaluated on the one
# trajectory the frozen scorer deploys per draw -- the deployed metric itself.
#
# ddim_sampling_eta=1.0 here. That is a DIFFERENT deployment distribution from the eta=0 one
# every previous navtest number was measured at, so eval must run at the same eta and the
# eta>0 baseline has to be re-measured before this stage's number means anything.
#
# Target: the 0.046 oracle gap. On navtest the 64-proposal group means 0.8243, the scorer
# picks 0.9485, the oracle pick is 0.9947.
set -euo pipefail

REPO=/data/navsim/VAR
PYTHON=/data/conda/envs/VAR/bin/python

# The Stage 2 result in full (40 epochs, from scratch). It is loaded twice over: as the
# initial weights, and -- because the BC anchor is a deepcopy of the decoder taken at the
# first training step, before any optimizer step -- as the frozen teacher the anchor leashes
# to. That is why a mid-run Lightning resume is refused below: on resume the deepcopy would
# snapshot the partly-trained policy and the leash would follow the thing it is restraining.
STAGE2_CKPT="${STAGE2_CKPT:-/data/navsim/VAR/exp/var/train_stage2/08.11_18.15/lightning_logs/version_2/checkpoints/last.ckpt}"

# ---- edit me: reward weights ----------------------------------------------------------
# Reward of one draw = noc * dac * (EP*w_ep + TTC*w_ttc + C*w_c) / (w_ep + w_ttc + w_c).
# noc and dac are multiplicative and carry no weight; ddc is not in the reward at all
# (it is weighted 0.0 in the deployed score too). These three are the whole reward.
#
# At 5/5/2 the reward IS the deployed PDM score, so a rising `grpo_reward` is unambiguously a
# rising navtest score. Change that and the two curves stop being the same quantity.
#
# Progress is where the entire gap lives (+0.0388 oracle-vs-deployed on ego_progress, <=0.0033
# on every other sub-metric), which is why w_ep is the one worth raising. recogdrive uses 10.0.
# The counter-argument, measured here: at 10.0 the reward values 1 unit of EP at 2 units of TTC
# while deployment values them 1:1, which halves the penalty on the progress-for-safety trade
# that lost all four earlier RL runs (ep37 vs ep39: EP +0.0088 / TTC -0.0107 = -0.0057 deployed
# but only -0.0029 at w_ep=10).
#
# These are reward-only. They are NOT agent.config.ttc / agent.config.comfort, which are the
# scorer head's argmax weights -- moving those changes which trajectory gets deployed, i.e. the
# reward's subject rather than its weighting.
REWARD_EP_WEIGHT="${REWARD_EP_WEIGHT:-5.0}"
REWARD_TTC_WEIGHT="${REWARD_TTC_WEIGHT:-5.0}"
REWARD_COMFORT_WEIGHT="${REWARD_COMFORT_WEIGHT:-2.0}"

# ---- edit me: loss weights ------------------------------------------------------------
#   L = GRPO_WEIGHT * (policy_loss + BC_COEF * bc_loss) + FINAL_SCORE_WEIGHT * final_score_loss
# Every other one of the 15 loss weights is 0.0 in the config; this stage is these three.
#
# GRPO_WEIGHT       the policy gradient. 0.0 turns this run into a scorer-only fit -- the
#                   pre-flight check below refuses it rather than let it look like it worked.
# BC_COEF           weight of the BC distillation leash toward the frozen Stage 2 decoder.
#                   0.1 is recogdrive's working value. 0.0 removes the leash entirely and skips
#                   the teacher rollout (cheaper per step); the earlier leash-free RWR run let
#                   the proposal pool collapse toward the single safest trajectory.
# FINAL_SCORE_WEIGHT  keeps the scorer head regressing the true PDM score. Not optional in
#                   spirit: the reward is defined as the score of whatever the scorer's argmax
#                   deploys, so if the scorer is not recalibrated while the DiT distribution
#                   moves under it, the reward stops being the deployed metric.
GRPO_WEIGHT="${GRPO_WEIGHT:-1.0}"
BC_COEF="${BC_COEF:-0.1}"
FINAL_SCORE_WEIGHT="${FINAL_SCORE_WEIGHT:-1.0}"
# --------------------------------------------------------------------------------------

# navtrain VLM cache, same one Stage 2 trained on -- the policy being post-trained has to see
# the same conditioning it was fit under.
VLM_CACHE=/mnt/navsimtraincache/navtrain_cache_traj_original

cd "${REPO}"
source tools/env.sh

# ChainFlowVLALoss takes **kwargs, so a config whose GRPO branch is missing or disabled runs
# as a plain Stage 2 IL fit and looks like it worked. Assert the four things that make this
# stage what it claims to be, before burning a pod on it.
GRPO_WEIGHT="${GRPO_WEIGHT}" "${PYTHON}" - <<'EOF'
import inspect
import os
from omegaconf import OmegaConf

from navsim.agents.chainflow_vla.decoders.decoder_traj.dit import DiffusionTrajectoryDecoder
from navsim.agents.chainflow_vla.losses.loss import ChainFlowVLALoss

assert "grpo_weight" in inspect.signature(ChainFlowVLALoss.__init__).parameters, (
    "ChainFlowVLALoss takes no explicit grpo_weight; **kwargs would swallow it silently."
)
for name in ("_forward_train_grpo", "grpo_logprobs", "grpo_bc_logprobs"):
    assert hasattr(DiffusionTrajectoryDecoder, name), f"DiT is missing {name}."

cfg = OmegaConf.load(
    "navsim/planning/script/config/common/agent/chainflow_vla_stage3_grpo.yaml"
)
assert bool(cfg.config.grpo.enabled), "agent.config.grpo.enabled is false."
# The effective value, not the yaml's -- the edit-me block above overrides it every run.
assert float(os.environ["GRPO_WEIGHT"]) > 0.0, (
    "GRPO_WEIGHT is 0: this would run as a scorer-only fit and still look like it worked."
)
assert float(cfg.config.ddim_sampling_eta) > 0.0, (
    "ddim_sampling_eta must be > 0: at eta=0 every DDIM step is a Dirac delta and there is "
    "no per-step density to differentiate."
)
EOF

if [[ ! -s "${STAGE2_CKPT}" ]]; then
  echo "STAGE2_CKPT does not exist or is empty: ${STAGE2_CKPT}" >&2
  exit 1
fi
if [[ -n "${TRAIN_RESUME_CKPT_PATH:-}" ]]; then
  echo "Full Lightning resume is not supported here: the BC anchor is snapshotted at the" >&2
  echo "first training step, so resuming would anchor to the partly-trained policy." >&2
  exit 1
fi

EXPERIMENT_NAME="${EXPERIMENT_NAME:-train_stage3_grpo}"
GPUS_PER_NODE="${GPUS_PER_NODE:-$(nvidia-smi -L | wc -l)}"

# base_lr is tuned for 8 GPUs x batch 6 = effective batch 48; accumulate to hold that.
ACCUM=$(( (8 + GPUS_PER_NODE - 1) / GPUS_PER_NODE ))
if (( 8 % GPUS_PER_NODE != 0 )); then
  echo "WARNING: ${GPUS_PER_NODE} GPUs does not divide 8; effective batch will be $((6 * GPUS_PER_NODE * ACCUM)) instead of 48." >&2
fi

# auto_resume already skips its glob when agent.checkpoint_path is set, but say it out loud:
# a relaunch of this stage must start from Stage 2, never from a sibling Stage 3 run.
overrides="trainer.params.accumulate_grad_batches=${ACCUM} auto_resume=false"

# The edit-me blocks, as hydra overrides. Passed on every run rather than only when they differ
# from the yaml, so `code/hydra/overrides.yaml` in the run dir always records what was used.
overrides="${overrides} agent.config.grpo.reward_progress_weight=${REWARD_EP_WEIGHT}"
overrides="${overrides} agent.config.grpo.reward_ttc_weight=${REWARD_TTC_WEIGHT}"
overrides="${overrides} agent.config.grpo.reward_comfort_weight=${REWARD_COMFORT_WEIGHT}"
overrides="${overrides} agent.config.grpo.bc_coef=${BC_COEF}"
overrides="${overrides} agent.loss.grpo_weight=${GRPO_WEIGHT}"
overrides="${overrides} agent.loss.final_score_weight=${FINAL_SCORE_WEIGHT}"

if [[ -n "${MAX_STEPS:-}" ]]; then
  overrides="${overrides} trainer.params.limit_train_batches=${MAX_STEPS} trainer.params.max_epochs=1"
fi
if [[ -n "${TRAIN_EXTRA_OVERRIDES:-}" ]]; then
  overrides="${overrides} ${TRAIN_EXTRA_OVERRIDES}"
fi

reward_denom=$(awk "BEGIN{print ${REWARD_EP_WEIGHT}+${REWARD_TTC_WEIGHT}+${REWARD_COMFORT_WEIGHT}}")
echo "[stage3] reward = noc*dac*(${REWARD_EP_WEIGHT}*EP + ${REWARD_TTC_WEIGHT}*TTC + ${REWARD_COMFORT_WEIGHT}*C)/${reward_denom}"
echo "[stage3] loss   = ${GRPO_WEIGHT}*(policy + ${BC_COEF}*bc) + ${FINAL_SCORE_WEIGHT}*final_score"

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
