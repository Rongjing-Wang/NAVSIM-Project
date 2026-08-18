#!/usr/bin/env bash
# VAR Stage 3 EPDMS (NAVSIM v2) eval of a DiffGRPO checkpoint on navtest.
#
#   bash /data/navsim/VAR/tools/run_eval_stage3_epdms.sh                            # CHECKPOINT below
#   HUMAN_PENALTY_FILTER=true bash /data/navsim/VAR/tools/run_eval_stage3_epdms.sh  # EPDMS instead of EPDMS*
#   MAX_SCENES=20 bash /data/navsim/VAR/tools/run_eval_stage3_epdms.sh              # smoke test
#   CHECKPOINT=.../epoch-epoch=01-step-step=2870.ckpt bash /data/navsim/VAR/tools/run_eval_stage3_epdms.sh
#
# Which checkpoint to score is the one thing that changes every run, so it is a plain assignment
# right below the header -- edit it in place, or override it from the environment for a one-off.
#
# Same two knobs as the PDMS pair, for the same reasons:
#   ETA defaults to 1.0, the distribution Stage 3 trained at. ETA=0 is the setting every
#   pre-Stage-3 number was measured at.
#   HUMAN_PENALTY_FILTER=false -> EPDMS* (default), true -> EPDMS (leaderboard). See
#   /data/navsim/VAR/tools/run_eval_stage2_epdms.sh for what the filter actually waives.
#
# AGENT is chainflow_vla_stage2 on purpose, NOT the stage3 config -- identical reasoning to
# /data/navsim/VAR/tools/run_eval_stage3.sh: the two state_dicts have identical key sets, the only
# eval-relevant config difference is ddim_sampling_eta which this script sets explicitly, and
# routing through stage2 avoids the stage3 config's `grpo.enabled && eta <= 0` guard
# (/data/navsim/VAR/navsim/agents/chainflow_vla/decoders/decoder_traj/dit.py:218) firing on ETA=0.
#
# eta>0 draws with torch.randn_like and is NOT pinned by diffusion_eval_noise_seed (that seed only
# fixes the initial x_T), so an eta=1 score carries run-to-run variance. Read a delta under 0.001 as
# noise, and re-run rather than trusting one number.
#
# MAX_SCENES breaks two_frame_extended_comfort (it pairs each token with the preceding token of the
# same log), so a smoke run checks wiring only -- its score is not comparable to a full run.
set -euo pipefail

# ---- edit me -------------------------------------------------------------------------
CHECKPOINT="${CHECKPOINT:-/data/navsim/VAR/exp/var/train_stage3_grpo/08.17_19.08/lightning_logs/version_0/checkpoints/epoch-epoch=03-step-step=5740.ckpt}"
# --------------------------------------------------------------------------------------

if [[ ! -s "${CHECKPOINT}" ]]; then
  echo "[epdms_stage3] CHECKPOINT does not exist or is empty: ${CHECKPOINT}" >&2
  exit 1
fi

ETA="${ETA:-1.0}"
eta_tag="eta${ETA//./_}"

HUMAN_PENALTY_FILTER="${HUMAN_PENALTY_FILTER:-true}"
case "${HUMAN_PENALTY_FILTER}" in
  false) filter_tag="" ;;
  true)  filter_tag="_filtered" ;;
  *) echo "[epdms_stage3] HUMAN_PENALTY_FILTER must be 'true' or 'false', got '${HUMAN_PENALTY_FILTER}'" >&2; exit 1 ;;
esac

# `+` prefix is required: /data/navsim/VAR/navsim/planning/script/config/common/agent/chainflow_vla_stage2.yaml
# has no ddim_sampling_eta key and Hydra struct mode refuses to add one without it.
# /data/navsim/VAR/navsim/agents/chainflow_vla/decoders/decoder_traj/dit.py:198 defaults the
# attribute to 0.0, which is what every pre-Stage-3 number was measured at.
overrides="+agent.config.ddim_sampling_eta=${ETA}"
if [[ -n "${EVAL_EXTRA_OVERRIDES:-}" ]]; then
  overrides="${overrides} ${EVAL_EXTRA_OVERRIDES}"
fi

# The base script's default OUTPUT_DIR is keyed on EXPERIMENT_NAME alone, so every Stage 3
# checkpoint at every eta would land in one folder. Pin it next to the run, keeping run + eta +
# filter + epoch.
if [[ -z "${OUTPUT_DIR:-}" ]]; then
  ckpt_tag="$(basename "${CHECKPOINT}" .ckpt)"
  ckpt_tag="${ckpt_tag//=/-}"
  if [[ "${CHECKPOINT}" == */lightning_logs/* ]]; then
    OUTPUT_DIR="${CHECKPOINT%%/lightning_logs/*}/epdms_${eta_tag}${filter_tag}/${ckpt_tag}"
  else
    OUTPUT_DIR="$(dirname "${CHECKPOINT}")/epdms_${eta_tag}${filter_tag}/${ckpt_tag}"
  fi
fi

echo "[epdms_stage3] checkpoint = ${CHECKPOINT}"
echo "[epdms_stage3] eta        = ${ETA}"
echo "[epdms_stage3] filter     = ${HUMAN_PENALTY_FILTER}"
echo "[epdms_stage3] output_dir = ${OUTPUT_DIR}"

AGENT=chainflow_vla_stage2 \
EXPERIMENT_NAME="${EXPERIMENT_NAME:-navtest_stage3_epdms_${eta_tag}${filter_tag}}" \
CHECKPOINT="${CHECKPOINT}" \
HUMAN_PENALTY_FILTER="${HUMAN_PENALTY_FILTER}" \
EVAL_EXTRA_OVERRIDES="${overrides}" \
OUTPUT_DIR="${OUTPUT_DIR}" \
  bash /data/navsim/VAR/tools/run_eval_stage2_epdms.sh
