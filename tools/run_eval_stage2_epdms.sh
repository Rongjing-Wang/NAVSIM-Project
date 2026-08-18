#!/usr/bin/env bash
# EPDMS (NAVSIM v2) eval of a checkpoint on navtest.
#
# Reuses the v1 metric cache as-is -- EPDMS needs no cache rebuild. The v1 PDMS path
# (/data/navsim/VAR/tools/run_eval_stage2.sh) is untouched and still runs; this is a parallel
# entrypoint.
#
# Run inside the rlaunch pod (needs the navsimtraincache mount for the VLM cache):
#   bash /data/navsim/VAR/tools/run_eval_stage2_epdms.sh                            # EPDMS*  (filter off)
#   HUMAN_PENALTY_FILTER=true bash /data/navsim/VAR/tools/run_eval_stage2_epdms.sh  # EPDMS   (filter on)
#   MAX_SCENES=20 bash /data/navsim/VAR/tools/run_eval_stage2_epdms.sh              # smoke test
#   GPUS_PER_NODE=1 bash /data/navsim/VAR/tools/run_eval_stage2_epdms.sh            # single GPU
#   CHECKPOINT=/data/navsim/VAR/exp/var/train_stage2/08.11_18.15/lightning_logs/version_2/checkpoints/last.ckpt \
#     bash /data/navsim/VAR/tools/run_eval_stage2_epdms.sh
#
# For a Stage 3 checkpoint use /data/navsim/VAR/tools/run_eval_stage3_epdms.sh instead: it pins
# ddim_sampling_eta (the one config difference that changes the score) and keeps the output dirs
# apart. A Stage 3 state_dict loads under the stage2 agent config unchanged -- GRPO adds no
# parameters, its BC reference decoder lives in a plain list so nn.Module never registers it.
#
# ---------------------------------------------------------------------------------------
# EPDMS* vs EPDMS -- HUMAN_PENALTY_FILTER
# ---------------------------------------------------------------------------------------
# The filter waives any sub-metric the human driver also fails on that token. It is the only
# difference between the two numbers papers report:
#
#   HUMAN_PENALTY_FILTER=false  -> EPDMS*  what a paper usually reports as its own number
#   HUMAN_PENALTY_FILTER=true   -> EPDMS   the leaderboard number; scoring cost doubles,
#                                          because the human trajectory is simulated and
#                                          scored as well
#
# Measured on the ChainFlow-VLA stage2 checkpoint (navtest, 12146 tokens, the two runs differ
# only in this flag):
#
#              filter=false   filter=true      delta
#   score          0.891387      0.904899    +0.0135
#   lane_keeping   0.847851      0.953400    +0.1055   <- 1282 tokens (10.6%) waived
#   ddc            0.988185      0.989009    +0.0008   <- 10 tokens waived
#   other 7 subs          =             =          0   <- the human never scores exactly 0
#
# So the filter is a lane_keeping story: a raw LK of ~0.85 is NOT comparable to a published
# LK of 92-98, those are post-filter values. It can never move two_frame_extended_comfort --
# the SceneAggregator fills that column in after the filter has already run.
#
# EXPERIMENT_NAME defaults are kept distinct per mode so the two runs cannot overwrite each
# other's CSV. Do not set the flag through EVAL_EXTRA_OVERRIDES; hydra would see the key twice.
# ---------------------------------------------------------------------------------------
#
# Both unpaired-token policies land in every CSV: `score` waives the TFEC weight for tokens
# with no adjacent frame (denominator 14, what the official navtest v2 script does) and
# `score_unpaired_zero` keeps it at full weight (denominator 16). On navtest 17% of tokens are
# unpaired, so the two differ by ~0.02 -- always say which one a quoted EPDMS is.
#
# TWO_FRAME_EXTENDED_COMFORT pairs each token with the preceding token of the same log, so
# MAX_SCENES subsampling leaves most tokens unpaired and their TFEC weight drops out. Smoke
# runs are for wiring, not for a comparable number.
set -euo pipefail

# Lightning's checkpoint filenames contain '=' (epoch-epoch=03-step-step=5740.ckpt) and hydra's
# override grammar is ANTLR-based: an unescaped '=' inside a value is a parse error, not a literal.
# Same helper the v1 PDMS entrypoint uses.
hydra_escape_value() {
  printf '%s' "$1" | sed 's/=/\\=/g'
}

PYTHON=/data/conda/envs/VAR/bin/python
CHECKPOINT="${CHECKPOINT:-/data/navsim/VAR/exp/var/train_stage3_grpo/08.17_19.08/lightning_logs/version_0/checkpoints/epoch-epoch=00-step-step=1435.ckpt}"
METRIC_CACHE="${METRIC_CACHE:-/mnt/tf-mdriver-jfs/dataset/navsim/mdriver_release/metric_cache}"
# Precomputed InternVL hidden states, the same cache the v1 PDMS eval reads.
VLM_CACHE="${VLM_CACHE:-/mnt/navsimtraincache/navtest_recogdrive_vlm2B_traj_cache_first_forward}"

if [[ ! -s "${CHECKPOINT}" ]]; then
  echo "[epdms] CHECKPOINT does not exist or is empty: ${CHECKPOINT}" >&2
  exit 1
fi

# The DINOv2 backbone weight in the agent config is a relative path, so the working
# directory has to be the repo root.
cd /data/navsim/VAR
source /data/navsim/VAR/tools/env.sh

AGENT="${AGENT:-chainflow_vla_stage2}"
HUMAN_PENALTY_FILTER="${HUMAN_PENALTY_FILTER:-true}" # true=EPDMS, false=EPDMS*
case "${HUMAN_PENALTY_FILTER}" in
  false) METRIC_LABEL="EPDMS*"; DEFAULT_EXPERIMENT_NAME="navtest_stage2_epdms" ;;
  true)  METRIC_LABEL="EPDMS";  DEFAULT_EXPERIMENT_NAME="navtest_stage2_epdms_filtered" ;;
  *) echo "[epdms] HUMAN_PENALTY_FILTER must be 'true' or 'false', got '${HUMAN_PENALTY_FILTER}'" >&2; exit 1 ;;
esac
EXPERIMENT_NAME="${EXPERIMENT_NAME:-${DEFAULT_EXPERIMENT_NAME}}"
TRAIN_TEST_SPLIT="${TRAIN_TEST_SPLIT:-navtest}"
GPUS_PER_NODE="${GPUS_PER_NODE:-$(nvidia-smi -L | wc -l)}"
OUTPUT_DIR="${OUTPUT_DIR:-/data/navsim/VAR/exp/var/${EXPERIMENT_NAME}/epdms}"

export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
# `python -m` puts the cwd on sys.path, which the installed navsim (pointing at
# SparseDriveV2) would otherwise shadow.
export PYTHONPATH="/data/navsim/VAR${PYTHONPATH:+:${PYTHONPATH}}"

cmd=(
  "${PYTHON}"
  -m torch.distributed.run
  --standalone
  "--nproc_per_node=${GPUS_PER_NODE}"
  /data/navsim/VAR/navsim/planning/script/run_epdms_score_multi_gpu.py
  "--config-name=default_run_epdms_score_gpu"
  "experiment_name=${EXPERIMENT_NAME}"
  "train_test_split=${TRAIN_TEST_SPLIT}"
  "metric_cache_path=${METRIC_CACHE}"
  "agent=${AGENT}"
  "agent.checkpoint_path=$(hydra_escape_value "${CHECKPOINT}")"
  "++agent.checkpoint_strict_load=true"
  "agent.config.vlm_feature_cache_path=${VLM_CACHE}"
  "scorer.config.human_penalty_filter=${HUMAN_PENALTY_FILTER}"
  "output_dir=${OUTPUT_DIR}"
  # Lightning otherwise resolves devices="auto" to every visible GPU, which mismatches
  # the world size torchrun actually launched.
  "++trainer.params.devices=${GPUS_PER_NODE}"
)

if [[ -n "${MAX_SCENES:-}" ]]; then
  cmd+=( "train_test_split.scene_filter.max_scenes=${MAX_SCENES}" )
fi

if [[ -n "${EVAL_EXTRA_OVERRIDES:-}" ]]; then
  # shellcheck disable=SC2206
  extra_overrides=( ${EVAL_EXTRA_OVERRIDES} )
  cmd+=( "${extra_overrides[@]}" )
fi

mkdir -p "${OUTPUT_DIR}"

echo "[epdms] metric=${METRIC_LABEL} (human_penalty_filter=${HUMAN_PENALTY_FILTER}) | experiment=${EXPERIMENT_NAME}"
echo "[epdms] agent=${AGENT} | split=${TRAIN_TEST_SPLIT} | gpus=${GPUS_PER_NODE}"
echo "[epdms] checkpoint=${CHECKPOINT}"
echo "[epdms] metric_cache=${METRIC_CACHE}"
echo "[epdms] output=${OUTPUT_DIR}"
printf '[epdms] '
printf '%q ' "${cmd[@]}"
printf '\n'

"${cmd[@]}" 2>&1 | tee "/data/navsim/VAR/exp/${EXPERIMENT_NAME}.log"
