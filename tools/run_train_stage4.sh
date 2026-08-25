#!/usr/bin/env bash
# VAR Stage 4: reward-guided selector fine-tune on top of a frozen Stage 2 checkpoint.
#
# Run inside the rlaunch pod:
#   MAX_STEPS=50 bash tools/run_train_stage4.sh    # smoke test
#   bash tools/run_train_stage4.sh                 # full run, 4 epochs on navtrainval
#
# What it trains: `score_decoder.rl_residual_head`, ~0.4M parameters, and nothing else. The VLA, the
# AR head, the DiT and the six BCE score heads are all frozen by `config.rl_residual_only`, and the
# model is built in eval mode, so the 64 proposals are the deterministic deployment proposals
# (eta 0, seed 27) and the head learns to re-rank exactly the pool it will face at deployment.
#
# Why this instead of more Stage 3. Stage 3 moves the DiT and its advantage is almost proportional to
# delta ego_progress: within a K=8 group of one scene, noc/dac/ttc barely vary (reward std 0.0122
# mean / 0.0343 max, against ~0.34 for a group containing a collision), so ~95% of the gradient says
# "go faster". Off the released Stage 2 that cost 0.948468 -> 0.945308 at ep0, t=-3.45, with EP up and
# every other sub-metric down. No reward reweighting fixes a one-axis gradient.
#
# What this stage is instead. The gain is already inside the released Stage 2's own 64-proposal pool,
# and it is one-sided. On 300 navtrain scenes, oracle pick minus deployed pick:
#   ego_progress +0.017279   noc / dac / ttc / comfort  exactly 0.000000
#   oracle_gap 0.007199, score-level hit 0.7767, Spearman(logits, reward) 0.5357
# 77.7% of tokens already pick a tie-band-optimal proposal and contribute no gradient; 79% of the gap
# is in the worst 10% of scenes. So no trajectory has to be made faster and nothing has to be traded:
# the head only has to promote a proposal that is already in the pool and already at least as safe.
#
# Honest name for the objective: it is not a bandit. All 64 proposal rewards are observed every step
# (`scoring["target_scores"]` comes from the same simulator that supervises Stage 2), so this is
# full-information reward-guided ranking, not RL. The `rl_*` key names are historical.
#
# The untested clause is `rl_safety_guard`. Four earlier reward-driven attempts on this scorer all
# raised ego_progress by 0.003-0.005 and paid 0.007-0.032 of ttc for it; the guard makes that trade
# unrepresentable by refusing to promote anything worse than the base argmax on noc, dac or ttc, and
# by pushing such proposals down. It has never been run. Read `rl_safe_frac` and the per-sub-metric
# navtest split before the aggregate.
#
# Wiring check, and it is exact rather than statistical: the head's last layer is zero-initialised
# and absent from a Stage 2 checkpoint, so scoring the INIT through this stage's agent config must
# reproduce the init's navtest score to the last digit:
#   CHECKPOINT="${STAGE2_CKPT}" bash tools/run_eval_stage4.sh     # must print 0.948468
# Note a Stage 4 checkpoint can NOT be scored through tools/run_eval_stage3.sh: that routes through
# the stage2 agent, which builds no residual head, so strict=False would silently drop the only
# tensor this stage trained and reproduce the init every time.
set -euo pipefail

REPO=/data/navsim/VAR
PYTHON=/data/conda/envs/VAR/bin/python

# The init, and the checkpoint every number in this header was measured on: the released Stage 2,
# 0.948468 on full navtest. This is also the checkpoint the selector-gap diagnostic above was run
# against, so its oracle_gap of 0.007199 is this run's actual headroom.
#
# VAR's own Stage 2 (exp/var/train_stage2/08.18_20.23/.../last.ckpt, 0.940660) is the alternative,
# and its gap is far larger -- oracle_gap 0.0195, hit 0.617 -- so it has more to win. It is not the
# default because the goal is the highest absolute score, not the largest delta.
STAGE2_CKPT="${STAGE2_CKPT:-/data/navsim/ChainFlow-VLA/weights/stage_2/stage2_navtrainval_9485.ckpt}"

# ---- edit me: capacity -----------------------------------------------------------------
# RESIDUAL_BOUND  the cap on the correction, in base-logit units. The base score is a log-space
#                 weighted sum, not a PDM score in [0,1], and its within-scene spread across the 64
#                 proposals is ~0.3. Two proposals can only swap if their base logits are within
#                 2*BOUND, so this is the capacity knob: at 0.05 roughly a quarter of the gap is out
#                 of reach by construction, which is deliberate -- it keeps the head an edit to the
#                 Stage 2 ranking rather than a replacement of it. An earlier unbounded version
#                 reached 0.46 and overwrote the ranking wholesale, scoring 0.9326.
#                 Raise it only after 0.05 is measured, and read `rl_residual`: parked near the bound
#                 means the head is saturated and the ranking is being replaced, not edited.
# RL_MARGIN       how much the promoted proposal must beat the opponent by. Enters the reachability
#                 gate as slack = (2*BOUND - MARGIN) * REACH_FRACTION.
# RL_REACH_FRACTION  fraction of the theoretical swap range the objective is allowed to ask for.
#                 Below 1.0 so a demanded swap can be made without pinning tanh at its limit; asking
#                 for out-of-reach swaps is how the listwise-CE predecessor saturated inside 1/5 of
#                 an epoch.
# RL_TIE_BAND     a proposal counts as good if its true PDM score is within this of the group best.
#                 Not 0: ~22.6 of 64 proposals sit within 1e-3 of the oracle, so naming a single
#                 argmax would be arbitrary, and the cheapest one to lift is whichever of them the
#                 frozen scorer already ranks highest.
# RL_ANCHOR_WEIGHT  weight on the L2 term pulling (pdm_score - pdm_score_base) back to 0. A leash,
#                 not the objective: without it the correction drifts wherever the hinge is silent,
#                 which is most of the pool.
RESIDUAL_BOUND="${RESIDUAL_BOUND:-0.05}"
RL_MARGIN="${RL_MARGIN:-0.01}"
RL_REACH_FRACTION="${RL_REACH_FRACTION:-0.7}"
RL_TIE_BAND="${RL_TIE_BAND:-1.0e-3}"
RL_ANCHOR_WEIGHT="${RL_ANCHOR_WEIGHT:-0.01}"

# ---- edit me: the safety guard ----------------------------------------------------------
# SAFETY_GUARD  refuse to promote any proposal that is worse than the base argmax on noc, dac or ttc,
#               and put such proposals into the opponent pool so the term pushes them down. This is
#               the one clause that distinguishes this attempt from the four that failed, all of which
#               bought ego_progress with ttc. false is the ablation arm, not a fallback -- run it only
#               to measure what the guard is worth, and expect it to reproduce the old failure.
SAFETY_GUARD="${SAFETY_GUARD:-true}"

# ---- edit me: run length / batch -------------------------------------------------------
# EPOCHS      agent.scheduler_args.num_epochs, and the only place to set it: default_training.yaml
#             derives trainer.params.max_epochs from it and T_max comes from
#             trainer.estimated_stepping_batches, so the cosine always spans the whole run.
#             4 is a guess here, not a measurement -- 77.7% of scenes contribute exactly zero
#             gradient, so the effective dataset is ~1/4 of navtrainval and there is not much to fit.
# BATCH_SIZE  per-GPU batch. LR is sqrt-scaled off global batch = BATCH_SIZE x GPUS_PER_NODE against
#             `lr_args.base_batch_size` (64), so 8 on 8 GPUs lands exactly on base_lr 1e-4.
#             Memory is well below Stage 2's despite the 12-step sampler running in the forward pass:
#             every module upstream of the head has requires_grad=False, so autograd stores
#             activations for the head alone.
EPOCHS="${EPOCHS:-4}"
BATCH_SIZE="${BATCH_SIZE:-8}"

# ---- edit me: validation ---------------------------------------------------------------
# VAL_BATCHES  trainer.params.limit_val_batches. 0.0 disables validation (the repo default), 1.0 is
#              the full val split: 214 of navtrain's 1192 logs.
# BEST_VAL     keep a second checkpoint at the best `val/score_epoch` -- the deployed PDM score of
#              the val split, not a loss.
#
# On by default, same reason as Stage 3: only 4 epochs exist and adjacent ones will be separated by
# about navtest's own ~0.002 resolution, so `last.ckpt` is close to a coin flip and picking the best
# of four *after scoring them on navtest* is selection on the test set.
VAL_BATCHES_EXPLICIT="${VAL_BATCHES+set}"
VAL_BATCHES="${VAL_BATCHES:-1.0}"
BEST_VAL="${BEST_VAL:-true}"
# --------------------------------------------------------------------------------------

# navtrain VLM cache, the same one Stage 2 trained on -- the frozen trunk has to see the conditioning
# it was fit under, or the pool the head learns to rank is not the pool it was measured on.
VLM_CACHE=/mnt/navsimtraincache/navtrain_cache_traj_original

cd "${REPO}"
source tools/env.sh

# ChainFlowVLALoss takes **kwargs and ScoreDecoder reads its rl_* keys with getattr defaults, so a
# config with a typo, a missing flag or a disabled branch runs as a frozen no-op and produces a
# perfectly plausible log with a flat loss curve. Assert what makes this stage what it claims to be.
SAFETY_GUARD="${SAFETY_GUARD}" "${PYTHON}" - <<'EOF'
import inspect
import os
from omegaconf import OmegaConf

from navsim.agents.chainflow_vla.chainflow_vla_model import ChainFlowVLAModel
from navsim.agents.chainflow_vla.decoders.decoder_score.score import ScoreDecoder
from navsim.agents.chainflow_vla.losses.loss import _RL_SAFETY_CHANNELS, ChainFlowVLALoss

params = inspect.signature(ChainFlowVLALoss.__init__).parameters
for name in ("rl_weight", "rl_margin", "rl_tie_band", "rl_reach_fraction",
             "rl_anchor_weight", "rl_safety_guard"):
    assert name in params, f"ChainFlowVLALoss takes no explicit {name}; **kwargs would swallow it."

# target_scores channel order is noc, dac, ego_progress, ttc, comfort, ddc, final -- so the guard's
# channels have to be (0, 1, 3). A silent reindex here would guard ego_progress and comfort instead,
# i.e. guard nothing and permit exactly the trade this stage exists to forbid.
assert _RL_SAFETY_CHANNELS == (0, 1, 3), (
    f"_RL_SAFETY_CHANNELS must be (noc, dac, ttc) = (0, 1, 3), got {_RL_SAFETY_CHANNELS}."
)
assert "rl_residual_head" in inspect.getsource(ScoreDecoder.__init__), (
    "ScoreDecoder builds no rl_residual_head."
)
assert "pdm_score_base" in inspect.getsource(ScoreDecoder.forward), (
    "ScoreDecoder.forward does not emit pdm_score_base; the objective's baseline would be the live "
    "score, and the target would chase the correction it is producing."
)
assert "rl_residual_head" in inspect.getsource(
    ChainFlowVLAModel._configure_trainable_parameters
), "the model does not freeze down to rl_residual_head; the whole trunk would train."

cfg = OmegaConf.load(
    "navsim/planning/script/config/common/agent/chainflow_vla_stage4_rl.yaml"
)
assert bool(cfg.config.rl_enabled), (
    "agent.config.rl_enabled is false: no residual head is built and rl_weight is inert."
)
assert bool(cfg.config.rl_residual_only), (
    "agent.config.rl_residual_only is false: the trunk would train, and the model would be built "
    "in train mode -- the DiT's one-step train branch instead of the deployment sampler."
)
assert float(cfg.loss.rl_weight) > 0.0, "agent.loss.rl_weight is 0: nothing would be optimized."
# `rl_residual_only` makes train_scorer irrelevant to what is frozen, but NOT to the reward:
# loss.py's skip_score_branch is gated on `not train_scorer` and lists rwr_weight and grpo_weight as
# the exceptions that keep the simulator alive -- rl_weight is not among them. So train_scorer=false
# would drop `target_scores`, the hinge would return its zeroed bundle, and the run would train
# nothing while logging a clean flat loss.
assert bool(cfg.config.train_scorer), (
    "agent.config.train_scorer is false: loss.py would skip the scoring call, and with no "
    "target_scores the hinge returns zeros -- the run would look fine and learn nothing."
)
# Every other term is structurally dead (nothing upstream of the head has requires_grad), so a
# non-zero weight here cannot train anything -- it can only misdescribe the run in the log.
dead = {k: float(v) for k, v in cfg.loss.items()
        if k.endswith("_weight") and not k.startswith("rl_") and float(v) != 0.0}
assert not dead, (
    f"non-zero non-rl loss weights {dead}: every upstream module is frozen, so these train nothing "
    f"and only make the run look like a Stage 2 fit."
)
# Absent, ddim_sampling_eta defaults to 0.0 (dit.py:198) and the sampler is the deployment sampler,
# which is the point: the head must rank the pool it will actually be given. A non-zero value would
# train it on a pool that never occurs.
eta = float(cfg.config.get("ddim_sampling_eta", 0.0))
assert eta == 0.0, (
    f"ddim_sampling_eta is {eta}: the training pool would not be the deployment pool."
)
assert not bool((cfg.config.get("grpo") or {}).get("enabled", False)), (
    "grpo.enabled is true: two objectives would move two different modules at once."
)
if os.environ["SAFETY_GUARD"] != "true":
    print("[stage4] WARNING rl_safety_guard=false -- this is the ablation arm. Every earlier "
          "reward-driven run of this scorer bought ego_progress with ttc and lost on navtest.")
EOF

if [[ ! -s "${STAGE2_CKPT}" ]]; then
  echo "STAGE2_CKPT does not exist or is empty: ${STAGE2_CKPT}" >&2
  exit 1
fi
if [[ "${BEST_VAL}" == "true" ]] && [[ "${VAL_BATCHES}" == "0.0" || "${VAL_BATCHES}" == "0" ]]; then
  echo "BEST_VAL=true with VAL_BATCHES=${VAL_BATCHES}: the val loop would never run, and the" >&2
  echo "monitor would look for a val/score_epoch that nothing logs." >&2
  exit 1
fi

EXPERIMENT_NAME="${EXPERIMENT_NAME:-train_stage4_rl}"
GPUS_PER_NODE="$(resolve_gpu_count)"

# base_lr is written for global batch 64; accumulate to hold the sample count on a smaller pod. Note
# this restores the sample count only -- the LR formula reads batch_size x num_gpus and ignores
# accumulation, so on fewer GPUs the LR still drops.
ACCUM=$(( (8 + GPUS_PER_NODE - 1) / GPUS_PER_NODE ))
if (( 8 % GPUS_PER_NODE != 0 )); then
  echo "WARNING: ${GPUS_PER_NODE} GPUs does not divide 8; effective batch will be $((BATCH_SIZE * GPUS_PER_NODE * ACCUM)) instead of $((BATCH_SIZE * 8))." >&2
fi

# auto_resume already skips its glob when agent.checkpoint_path is set, but say it out loud: a
# relaunch of this stage must start from the Stage 2 init, never from a sibling Stage 4 run.
overrides="trainer.params.accumulate_grad_batches=${ACCUM} auto_resume=false"
overrides="${overrides} dataloader.params.batch_size=${BATCH_SIZE}"

# The edit-me blocks as hydra overrides, passed on every run rather than only when they differ from
# the yaml, so `code/hydra/overrides.yaml` in the run dir always records what was used.
# config.rl_residual_bound is the single source of truth for the bound: loss.py:859 feeds it into the
# reachability gate, so setting it here keeps the gate and the tanh cap from disagreeing.
overrides="${overrides} agent.config.rl_residual_bound=${RESIDUAL_BOUND}"
overrides="${overrides} agent.loss.rl_margin=${RL_MARGIN}"
overrides="${overrides} agent.loss.rl_reach_fraction=${RL_REACH_FRACTION}"
overrides="${overrides} agent.loss.rl_tie_band=${RL_TIE_BAND}"
overrides="${overrides} agent.loss.rl_anchor_weight=${RL_ANCHOR_WEIGHT}"
overrides="${overrides} agent.loss.rl_safety_guard=${SAFETY_GUARD}"
overrides="${overrides} trainer.params.limit_val_batches=${VAL_BATCHES}"
overrides="${overrides} agent.best_val_checkpoint=${BEST_VAL}"
overrides="${overrides} agent.scheduler_args.num_epochs=${EPOCHS}"

if [[ -n "${MAX_STEPS:-}" ]]; then
  overrides="${overrides} trainer.params.limit_train_batches=${MAX_STEPS} trainer.params.max_epochs=1"
  # limit_val_batches is independent of limit_train_batches, so a 50-step smoke would otherwise sit
  # through the whole val split. 5 batches proves the val loop and the best-val checkpoint fire.
  if [[ -z "${VAL_BATCHES_EXPLICIT}" && "${BEST_VAL}" == "true" ]]; then
    VAL_BATCHES=5
    overrides="${overrides} trainer.params.limit_val_batches=${VAL_BATCHES}"
  fi
fi
if [[ -n "${TRAIN_EXTRA_OVERRIDES:-}" ]]; then
  overrides="${overrides} ${TRAIN_EXTRA_OVERRIDES}"
fi

global_batch=$(( BATCH_SIZE * GPUS_PER_NODE ))
lr=$(awk "BEGIN{printf \"%.4g\", 1e-4*sqrt(${global_batch}/64.0)}")
slack=$(awk "BEGIN{printf \"%.4g\", (2*${RESIDUAL_BOUND}-${RL_MARGIN})*${RL_REACH_FRACTION}}")
echo "[stage4] init   = ${STAGE2_CKPT}"
echo "[stage4] train  = score_decoder.rl_residual_head only; pdm_score = base + ${RESIDUAL_BOUND}*tanh(residual)"
echo "[stage4] loss   = hinge(margin ${RL_MARGIN}, tie band ${RL_TIE_BAND}, reachable deficit <= ${slack}) + ${RL_ANCHOR_WEIGHT}*anchor"
echo "[stage4] guard  = rl_safety_guard ${SAFETY_GUARD} (nothing worse than the base argmax on noc/dac/ttc may be promoted)"
echo "[stage4] batch  = ${BATCH_SIZE} x ${GPUS_PER_NODE} = ${global_batch} -> LR ${lr} (base 1e-4 @ 64, sqrt-scaled)"
echo "[stage4] val    = limit_val_batches ${VAL_BATCHES}, best_val_checkpoint ${BEST_VAL}"
echo "[stage4] length = ${EPOCHS} epochs${MAX_STEPS:+ (overridden to 1 by MAX_STEPS=${MAX_STEPS})}"
echo "[stage4] read   = rl_active_frac (scenes with something to fix), rl_swap_frac (selection already"
echo "[stage4]          good), rl_safe_frac (guard bite), rl_residual (saturation), train/score."

PYTHON_BIN="${PYTHON}" \
AGENT=chainflow_vla_stage4_rl \
CHAINFLOW_SCORE_BACKEND="${CHAINFLOW_SCORE_BACKEND:-torch_cuda}" \
TRAIN_TEST_SPLIT="${TRAIN_TEST_SPLIT:-navtrainval}" \
TRAIN_PRETRAIN_CKPT_PATH="${STAGE2_CKPT}" \
VLM_FEATURE_CACHE_PATH="${VLM_CACHE}" \
GPUS_PER_NODE="${GPUS_PER_NODE}" \
EXPERIMENT_NAME="${EXPERIMENT_NAME}" \
TRAIN_EXTRA_OVERRIDES="${overrides}" \
  bash scripts/training/train_chainflow_vla.sh \
  2>&1 | tee -a "${REPO}/exp/${EXPERIMENT_NAME}.log"
