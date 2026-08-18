#!/usr/bin/env bash
# Within-anchor reward-spread diagnostic, on the navtrain split Stage 3 will train on.
#
# The go/no-go for GRPO. Its group has to be K draws that share one conditioning, because the
# 64 proposals are 64 conditionings and no per-mode target can act on a ranking across them.
# So the number that decides whether the objective has any gradient is the std of the PDM
# reward over those K draws. The 0.046 oracle gap does NOT answer this -- it is measured across
# the 64 anchors. If within_std_mean is ~0, a hard-scene subset cannot rescue it: the advantage
# is 0 for every mode no matter how low the scene's absolute score is.
#
# Cost is K x 64 simulate+score per token, i.e. ~K x the oracle diagnostic. Keep MAX_SCENES small.
#
# Run inside the rlaunch pod:
#   bash tools/run_diag_noise_group.sh                        # 300 navtrain scenes, K=4
#   MAX_SCENES=20 bash tools/run_diag_noise_group.sh          # smoke test, verify the columns
#   NOISE_GROUPS=8 MAX_SCENES=200 bash tools/run_diag_noise_group.sh
#
# Reads, per token:
#   within_std_mean            std over K, averaged over the 64 modes -- what advantage divides by
#   within_nonzero_frac        fraction of modes whose K draws are not all identical
#   within_best_lift_mean      mean over modes of (best of K - the draw deployed today)
#   across_mode_std_group0     the across-anchor spread, for contrast with the above
#   deployed_best_lift         THE go/no-go number: each draw picks its own mode via its own scorer
#                              logits, so this is the gain at deployment with no group-0 conditioning
#   deployed_mode_stability    fraction of draws that deploy the same mode as draw 0
# plus <output>/navsim1_pdm_scores/<experiment_name>/<ts>_proposal_scores.pkl carrying
# group_true_scores [K, 64] and group_proposal_logits [K, 64] per token for offline analysis.
#
# `within_best_lift_at_selected` holds the mode fixed at group 0's argmax and therefore understates
# the opportunity -- it asks "how much better could this mode's draw be", conditioned on group 0's
# draw of it having looked best. `deployed_best_lift` is the de-biased version.
#
# The reward here is the TRAINING one (get_sub_score on ipad_metric_cache), whose progress term
# normalizes by the cached pdm_progress rather than by the best proposal in the batch. That is the
# reward Stage 3 would optimize, so it is the correct thing to measure -- but the `score` column is
# therefore NOT comparable to a navtest eval CSV.
set -euo pipefail

REPO=/data/navsim/VAR
PYTHON=/data/conda/envs/VAR/bin/python

# The Stage 2 policy Stage 3 would post-train, i.e. the 0.9407 navtest checkpoint.
CHECKPOINT="${CHECKPOINT:-/data/navsim/VAR/exp/var/train_stage2/08.11_18.15/lightning_logs/version_2/checkpoints/last.ckpt}"

# navtrain, not navtest: the spread has to be measured on the split the RL run will sample from,
# and this is the only navtrain metric cache carrying pdm_progress.
METRIC_CACHE=/mnt/tf-mdriver-jfs/dataset/navsim/baseline/ipad_metric_cache
VLM_CACHE=/mnt/navsimtraincache/navtrain_cache_traj_original

cd "${REPO}"
source tools/env.sh

EXPERIMENT_NAME="${EXPERIMENT_NAME:-navtrain_noise_group}"
GPUS_PER_NODE="${GPUS_PER_NODE:-$(nvidia-smi -L | wc -l)}"
MAX_SCENES="${MAX_SCENES:-300}"
NOISE_GROUPS="${NOISE_GROUPS:-4}"

if (( NOISE_GROUPS < 2 )); then
  echo "NOISE_GROUPS must be >= 2; one draw per anchor has no spread to measure." >&2
  exit 1
fi

overrides="agent.config.diffusion_noise_group_diagnostic=${NOISE_GROUPS}"
# navtrain's cache is the training MetricCache flavour (no `trajectory`, has `pdm_progress`), so
# the eval scorer cannot read it. This routes scoring through get_sub_score -- which is also the
# exact reward Stage 3 would optimize, so it is the right quantity to measure the spread of.
overrides="${overrides} train_metric_cache=true"
if [[ "${MAX_SCENES}" != "0" ]]; then
  overrides="${overrides} train_test_split.scene_filter.max_scenes=${MAX_SCENES}"
fi
if [[ -n "${EVAL_EXTRA_OVERRIDES:-}" ]]; then
  overrides="${overrides} ${EVAL_EXTRA_OVERRIDES}"
fi

PYTHON_BIN="${PYTHON}" \
AGENT=chainflow_vla_stage2 \
CHECKPOINT_PATH="${CHECKPOINT}" \
TRAIN_TEST_SPLIT="${TRAIN_TEST_SPLIT:-navtrain}" \
METRIC_CACHE_PATH="${METRIC_CACHE}" \
VLM_FEATURE_CACHE_PATH="${VLM_CACHE}" \
GPUS_PER_NODE="${GPUS_PER_NODE}" \
EXPERIMENT_NAME="${EXPERIMENT_NAME}" \
EVAL_SAVE_NAME=eval_noise_group \
EVAL_EXTRA_OVERRIDES="${overrides}" \
  bash scripts/evaluation/run_chainflow_vla_pdm_score_evaluation.sh \
  2>&1 | tee -a "${REPO}/exp/${EXPERIMENT_NAME}.log"
