#!/usr/bin/env bash
# Step 0 of the generator-side plan: measure what the diffusion decoder actually contributes
# to the 64-proposal pool, by scoring the AR anchors (proposal_list[-1], the tensor
# TrajectoryDecoder detaches at decoder_traj.py:67) alongside the post-diffusion proposals.
#
# The two modules are gradient-severed by that detach, so reward-weighted denoising can only
# target one of them. This eval decides which: if the diffusion delta already carries the
# oracle, train the DiT; if the AR anchors are where the score lives, the delta head is a
# rounding error and the AR decoder is the target.
#
# New CSV columns on top of the oracle diagnostic:
#   ar_mean_proposal_score, ar_oracle_score      absolute AR-anchor numbers
#   diffusion_mean_lift, diffusion_oracle_lift   post-diffusion minus AR, the decision numbers
#   diffusion_mode_improved_frac                 fraction of the 64 modes the delta improved
# and in <output>/navsim1_pdm_scores/<experiment_name>/<ts>_proposal_scores.pkl the per-token
# arrays ar_true_scores [64] and ar_true_subscores [64, 6] next to the existing ones.
#
# Cost is ~2x the oracle diagnostic (128 simulated proposals per scene instead of 64), which
# is itself ~30x a normal eval. Hence the small default -- the mean/oracle lift is a
# distribution-level number and does not need all 12146 tokens to be readable.
#
# Run inside the rlaunch pod:
#   MAX_SCENES=20 bash tools/run_eval_ar_gap.sh    # smoke test, verify the columns appear
#   bash tools/run_eval_ar_gap.sh                  # 400-scene measurement, the decision run
#   MAX_SCENES=0 bash tools/run_eval_ar_gap.sh     # full navtest, only if the 400 is ambiguous
set -euo pipefail

REPO=/data/navsim/ChainFlow-VLA
PYTHON=/data/conda/envs/chainflow-vla/bin/python
CHECKPOINT="${CHECKPOINT:-/data/navsim/ChainFlow-VLA/weights/stage_2/stage2_navtrainval_9485.ckpt}"
METRIC_CACHE=/mnt/tf-mdriver-jfs/dataset/navsim/mdriver_release/metric_cache
VLM_CACHE=/mnt/navsimtraincache/navtest_recogdrive_vlm2B_traj_cache_first_forward

cd "${REPO}"
source tools/env.sh

EXPERIMENT_NAME="${EXPERIMENT_NAME:-navtest_stage2_ar_gap}"
GPUS_PER_NODE="${GPUS_PER_NODE:-$(nvidia-smi -L | wc -l)}"
MAX_SCENES="${MAX_SCENES:-400}"

# ar_proposal_diagnostic implies oracle_diagnostic in run_pdm_score_multi_gpu.main, since the
# AR columns are deltas against the post-diffusion proposal scores.
overrides="ar_proposal_diagnostic=true"
if [[ "${MAX_SCENES}" != "0" ]]; then
  overrides="${overrides} train_test_split.scene_filter.max_scenes=${MAX_SCENES}"
fi

PYTHON_BIN="${PYTHON}" \
AGENT=chainflow_vla_stage2 \
CHECKPOINT_PATH="${CHECKPOINT}" \
METRIC_CACHE_PATH="${METRIC_CACHE}" \
VLM_FEATURE_CACHE_PATH="${VLM_CACHE}" \
GPUS_PER_NODE="${GPUS_PER_NODE}" \
EXPERIMENT_NAME="${EXPERIMENT_NAME}" \
EVAL_SAVE_NAME=eval_ar_gap \
EVAL_EXTRA_OVERRIDES="${overrides}" \
  bash scripts/evaluation/run_chainflow_vla_pdm_score_evaluation.sh \
  2>&1 | tee "${REPO}/exp/${EXPERIMENT_NAME}.log"
