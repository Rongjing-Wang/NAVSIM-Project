#!/usr/bin/env bash
# Oracle-selector diagnostic on navtest: score all 64 proposals per scene with the real
# simulator, so the CSV holds both the learned selector's score and a perfect selector's.
#
# Besides the oracle_* / selector_* CSV columns it writes
#   <output>/navsim1_pdm_scores/<experiment_name>/<ts>_proposal_scores.pkl
#     {token: {true_scores [64], proposal_logits [64], true_subscores [64, 6],
#              pred_subprobs [64, 6]}}
# so any further analysis of the selector runs offline instead of re-simulating.
#
# `pred_subprobs` is the six PDM heads' sigmoid per proposal, in the same column order as
# `true_subscores`. Feed the pkl to tools/analyze_scorer_calibration.py to ask whether the scorer
# already knows where the obstacles are -- the measurement that prices turning on `agent_pred` /
# `area_pred` before paying for a Stage 2 retrain.
#
# Scoring cost per scene is ~30x a normal eval.
#
# Run inside the rlaunch pod:
#   MAX_SCENES=20 bash tools/run_diag_oracle.sh    # smoke test, verify the columns first
#   MAX_SCENES=0 bash tools/run_diag_oracle.sh     # full navtest (12146 tokens), the real number
#   bash tools/run_diag_oracle.sh                  # 2000-scene subset
set -euo pipefail

REPO=/data/navsim/VAR
PYTHON=/data/conda/envs/VAR/bin/python
# VAR's own Stage 2, and the checkpoint Stage 3 initialises from (0.940660 on navtest at eta=0) --
# so a calibration verdict measured here is about the model a Stage 2 retrain would replace.
# The earlier oracle numbers quoted elsewhere (+0.0388 oracle-vs-deployed on ego_progress) were
# measured on ChainFlow-VLA's stage2_navtrainval_9485.ckpt instead; pass CHECKPOINT= to reproduce.
CHECKPOINT="${CHECKPOINT:-/data/navsim/VAR/exp/var/train_stage2/08.11_18.15/lightning_logs/version_2/checkpoints/last.ckpt}"
METRIC_CACHE=/mnt/tf-mdriver-jfs/dataset/navsim/mdriver_release/metric_cache
VLM_CACHE=/mnt/navsimtraincache/navtest_recogdrive_vlm2B_traj_cache_first_forward

cd "${REPO}"
source tools/env.sh

EXPERIMENT_NAME="${EXPERIMENT_NAME:-navtest_stage2_oracle}"
GPUS_PER_NODE="${GPUS_PER_NODE:-$(nvidia-smi -L | wc -l)}"
MAX_SCENES="${MAX_SCENES:-2000}"

overrides="oracle_diagnostic=true"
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
EVAL_SAVE_NAME=eval_oracle \
EVAL_EXTRA_OVERRIDES="${overrides}" \
  bash scripts/evaluation/run_chainflow_vla_pdm_score_evaluation.sh \
  2>&1 | tee "${REPO}/exp/${EXPERIMENT_NAME}.log"
