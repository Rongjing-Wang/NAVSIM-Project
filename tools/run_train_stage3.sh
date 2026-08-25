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
# Training samples at ddim_sampling_eta=1.0, because GRPO needs a per-step density. Deployment and
# validation sample at ddim_eval_sampling_eta=0.0, because eta>0 draws off the global RNG and makes
# a score depend on how the eval was sharded (0.00117 between 6 and 8 ranks on identical weights).
# The mismatch is not a compromise: 08.18_21.24 epoch=02 scores 0.941866 at eta=1 and 0.944038 at
# eta=0 on full navtest. Score checkpoints with tools/run_eval_stage3.sh, which defaults to ETA=0.
#
# Target: the 0.046 oracle gap. On navtest the 64-proposal group means 0.8243, the scorer
# picks 0.9485, the oracle pick is 0.9947.
#
# Result of the first two arms, both 4 epochs off the same Stage 2 init, differing in
# advantage_normalize -- but they ran on 6 vs 8 GPUs, which under the pre-08.20 LR bug also moved
# peak LR by 15% and reshaped the schedule, so this is not a clean single-variable delta.
# Full navtest at eta=0; all 8 measurements beat Stage 2's 0.940660:
#   epoch           ep0       ep1       ep2       ep3     4-epoch mean
#   none          0.942006  0.942709  0.944038  0.942848   0.942900  (t=+2.37 vs Stage 2)
#   group         0.941545  0.942176  0.942766  0.941603   0.942023  (t=+1.52)
#   none - group  +0.00046  +0.00053  +0.00127  +0.00125   +0.00088  (t=+2.14)
# Quote the 4-epoch mean, not the 0.944038 peak: the mean carries no epoch selection and still
# clears navtest's ~0.002 resolution, whereas the peak is a best-of-4 pick made on the test set
# while Stage 2 was only ever scanned at two epochs. Both arms peak at ep2 and lose ~0.0012 at
# ep3, so the peak location is reproducible across arms -- 4 epochs is about the right length.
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

# ---- edit me: advantage scale ----------------------------------------------------------
# What the group-centred reward difference is divided by. This is the knob that decides what the
# gradient is *about*, not just how big it is.
#
# ADVANTAGE_NORMALIZE  group = divide by the group's own std (textbook GRPO, what the 08.17 run
#                      used). That rescales every group to |advantage| ~ 1, so a group where one
#                      draw collides (reward std ~0.34) and a group whose draws differ only in
#                      progress (~0.006) push equally hard. Since ~98% of active groups are the
#                      second kind, ~98% of the gradient says "go faster" -- which is what the
#                      08.17 checkpoint did: EP +2.43 against TTC -1.33 / NC -0.27 / DAC -0.32,
#                      net +0.23. Stage 3's progress at Stage 2's safety would have been 94.91.
#                      none = divide by ADVANTAGE_SCALE instead, so the raw reward difference
#                      survives and an unsafe draw outweighs a slow one.
# ADVANTAGE_SCALE      the fixed divisor for `none`. 5e-3 leaves a progress-only group at
#                      |advantage| ~ 1, i.e. the LR keeps its old meaning on the common case.
# ADVANTAGE_CLIP       cap on |advantage| ('null' to disable). Bounds one group's step; it clamps a
#                      no_grad coefficient, so unlike `logprob_clamp` it kills no gradient.
ADVANTAGE_NORMALIZE="${ADVANTAGE_NORMALIZE:-none}"
ADVANTAGE_SCALE="${ADVANTAGE_SCALE:-5.0e-3}"
ADVANTAGE_CLIP="${ADVANTAGE_CLIP:-10.0}"

# ---- edit me: run length ----------------------------------------------------------------
# EPOCHS  agent.scheduler_args.num_epochs, and that is the only place to set it: default_training.yaml
#         derives trainer.params.max_epochs from it, and T_max comes from
#         trainer.estimated_stepping_batches, so the cosine always spans the whole run.
#         4 is the measured length -- both arms above peak at ep2 and give back ~0.0012 by ep3.
#         Raising it does not just add epochs, it stretches the cosine, so ep0-3 of an 8-epoch run
#         are not the ep0-3 in that table.
EPOCHS="${EPOCHS:-15}"

# ---- edit me: validation ----------------------------------------------------------------
# VAL_BATCHES  trainer.params.limit_val_batches. 0.0 disables validation (the repo default).
#              1.0 is the full val split: 214 of navtrain's 1192 logs.
# BEST_VAL     keep a second checkpoint at the best `val/score_epoch` -- the deployed PDM score of
#              the val split, not a loss.
#
# On by default here, and the reason is specific to this stage: it has only 4 epochs, they span
# 94.20-94.40 on navtest, and adjacent ones are separated by about the benchmark's own resolution.
# So `last.ckpt` is close to a coin flip, and quoting the best of the four *after scoring them on
# navtest* is selection on the test set -- which also gives this stage a bigger scan budget than
# the Stage 2 baseline it is compared against. Selecting on val fixes both.
#
# The val loop costs nothing structural: it runs the deployment sampler (no K=8 group, no backward)
# and at ddim_eval_sampling_eta=0.0 it makes no global-RNG draw, so the training stream is
# unchanged from a validation-off run.
VAL_BATCHES_EXPLICIT="${VAL_BATCHES+set}"
VAL_BATCHES="${VAL_BATCHES:-1.0}"
BEST_VAL="${BEST_VAL:-true}"

# ---- edit me: reward-std dump -----------------------------------------------------------
# STD_DUMP  directory to append one `token,reward_std` row per scene per step into, one file per
#           rank. Empty string disables it.
#
# On by default because it is free: ~5 MB per epoch, no extra forward pass, no synchronisation.
# What it buys is the gate. `drop_degenerate_groups: true` already zeroes any scene whose K draws
# all earn the same reward, so about half of navtrain contributes nothing but still pays for a
# full K=8 DDIM rollout. Feed this dump to tools/build_grpo_active_filter.py to get a scene_filter
# yaml of only the scenes that carried gradient, and pass it as TRAIN_TEST_SPLIT to the next run.
#
# Measured caveat, from split-half over K=8 on 300 navtrain scenes: the mask is 92.7% stable
# (phi +0.85), and a 4-draw mask kept 43.7% of scenes for a 2.29x speedup while retaining 84.0%
# of gradient mass. So the subset run is 2x faster but NOT gradient-identical -- 16% of the mass
# sits in the ~5% of scenes whose spread is small enough to flip.
STD_DUMP="${STD_DUMP-${REPO}/exp/${EXPERIMENT_NAME:-train_stage3_grpo}/grpo_std_dump/$(date +%m.%d_%H.%M)}"
# --------------------------------------------------------------------------------------

# navtrain VLM cache, same one Stage 2 trained on -- the policy being post-trained has to see
# the same conditioning it was fit under.
VLM_CACHE=/mnt/navsimtraincache/navtrain_cache_traj_original

cd "${REPO}"
source tools/env.sh

# ChainFlowVLALoss takes **kwargs, so a config whose GRPO branch is missing or disabled runs
# as a plain Stage 2 IL fit and looks like it worked. Assert the four things that make this
# stage what it claims to be, before burning a pod on it.
GRPO_WEIGHT="${GRPO_WEIGHT}" ADVANTAGE_NORMALIZE="${ADVANTAGE_NORMALIZE}" "${PYTHON}" - <<'EOF'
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
# Absent, DiffusionTrajectoryDecoder falls back to the training eta, and the val loop would score
# at eta=1 -- shard-dependent, noise the size of the epoch-to-epoch signal it is meant to resolve.
# It would still produce a val/score_epoch and still look like it worked.
assert float(cfg.config.ddim_eval_sampling_eta) == 0.0, (
    "ddim_eval_sampling_eta must be 0.0: validation and deployment have to be the reproducible "
    "eta, or best_val_checkpoint selects on eval noise."
)
# Cheap here, a ValueError several minutes into a launched run otherwise.
assert os.environ["ADVANTAGE_NORMALIZE"] in ("group", "none"), (
    f"ADVANTAGE_NORMALIZE must be 'group' or 'none', got "
    f"{os.environ['ADVANTAGE_NORMALIZE']!r}."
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
if [[ "${BEST_VAL}" == "true" ]] && [[ "${VAL_BATCHES}" == "0.0" || "${VAL_BATCHES}" == "0" ]]; then
  echo "BEST_VAL=true with VAL_BATCHES=${VAL_BATCHES}: the val loop would never run, and the" >&2
  echo "monitor would look for a val/score_epoch that nothing logs." >&2
  exit 1
fi

EXPERIMENT_NAME="${EXPERIMENT_NAME:-train_stage3_grpo}"
GPUS_PER_NODE="$(resolve_gpu_count)"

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
overrides="${overrides} agent.config.grpo.advantage_normalize=${ADVANTAGE_NORMALIZE}"
overrides="${overrides} agent.config.grpo.advantage_scale=${ADVANTAGE_SCALE}"
overrides="${overrides} agent.config.grpo.advantage_clip=${ADVANTAGE_CLIP}"
overrides="${overrides} agent.loss.grpo_weight=${GRPO_WEIGHT}"
overrides="${overrides} agent.loss.final_score_weight=${FINAL_SCORE_WEIGHT}"
overrides="${overrides} trainer.params.limit_val_batches=${VAL_BATCHES}"
overrides="${overrides} agent.best_val_checkpoint=${BEST_VAL}"
overrides="${overrides} agent.scheduler_args.num_epochs=${EPOCHS}"

if [[ -n "${MAX_STEPS:-}" ]]; then
  overrides="${overrides} trainer.params.limit_train_batches=${MAX_STEPS} trainer.params.max_epochs=1"
  # limit_val_batches is independent of limit_train_batches, so a 50-step smoke would otherwise sit
  # through the entire val split. 5 batches is enough to prove the val loop and the best-val
  # checkpoint fire.
  if [[ -z "${VAL_BATCHES_EXPLICIT}" && "${BEST_VAL}" == "true" ]]; then
    VAL_BATCHES=5
    overrides="${overrides} trainer.params.limit_val_batches=${VAL_BATCHES}"
  fi
fi
if [[ -n "${TRAIN_EXTRA_OVERRIDES:-}" ]]; then
  overrides="${overrides} ${TRAIN_EXTRA_OVERRIDES}"
fi

reward_denom=$(awk "BEGIN{print ${REWARD_EP_WEIGHT}+${REWARD_TTC_WEIGHT}+${REWARD_COMFORT_WEIGHT}}")
echo "[stage3] reward = noc*dac*(${REWARD_EP_WEIGHT}*EP + ${REWARD_TTC_WEIGHT}*TTC + ${REWARD_COMFORT_WEIGHT}*C)/${reward_denom}"
echo "[stage3] loss   = ${GRPO_WEIGHT}*(policy + ${BC_COEF}*bc) + ${FINAL_SCORE_WEIGHT}*final_score"
if [[ "${ADVANTAGE_NORMALIZE}" == "none" ]]; then
  echo "[stage3] adv    = (r - mean_k r)/${ADVANTAGE_SCALE}, clipped at ${ADVANTAGE_CLIP} -- cross-scene scale KEPT"
else
  echo "[stage3] adv    = (r - mean_k r)/std_k r -- cross-scene scale ERASED (pre-08.18 behaviour)"
fi
echo "[stage3] val    = limit_val_batches ${VAL_BATCHES}, best_val_checkpoint ${BEST_VAL}, eta 0.0"
echo "[stage3] length = ${EPOCHS} epochs${MAX_STEPS:+ (overridden to 1 by MAX_STEPS=${MAX_STEPS})}"
echo "[stage3] std    = ${STD_DUMP:-off}"

PYTHON_BIN="${PYTHON}" \
AGENT=chainflow_vla_stage3_grpo \
TRAIN_TEST_SPLIT="${TRAIN_TEST_SPLIT:-navtrainval}" \
TRAIN_PRETRAIN_CKPT_PATH="${STAGE2_CKPT}" \
VLM_FEATURE_CACHE_PATH="${VLM_CACHE}" \
GPUS_PER_NODE="${GPUS_PER_NODE}" \
EXPERIMENT_NAME="${EXPERIMENT_NAME}" \
VAR_GRPO_STD_DUMP="${STD_DUMP}" \
TRAIN_EXTRA_OVERRIDES="${overrides}" \
  bash scripts/training/train_chainflow_vla.sh \
  2>&1 | tee -a "${REPO}/exp/${EXPERIMENT_NAME}.log"
