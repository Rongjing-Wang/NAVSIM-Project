#!/usr/bin/env bash
# VAR Stage 3 eval: PDM score of a DiffGRPO checkpoint on navtest.
#
#   bash /data/navsim/VAR/tools/run_eval_stage3.sh                 # CHECKPOINT below, eta=1.0
#   ETA=0 bash /data/navsim/VAR/tools/run_eval_stage3.sh           # the pre-Stage-3 setting
#   MAX_SCENES=20 bash /data/navsim/VAR/tools/run_eval_stage3.sh   # smoke test
#   CHECKPOINT=.../epoch-epoch=01-step-step=2870.ckpt bash /data/navsim/VAR/tools/run_eval_stage3.sh
#
# Which checkpoint to score is the one thing that changes every run, so it is a plain assignment
# right below the header -- edit it in place, or override it from the environment for a one-off.
#
# ETA defaults to 0: the setting every pre-Stage-3 number was measured at, and the only one that
# reproduces. At eta=0 the x_T -> x_0 map is deterministic and x_T is seeded per token, so the score
# does not depend on how the eval was sharded. ETA=1.0 is the distribution Stage 3 trained at, and
# is not reproducible across pods -- see the note below before quoting one.
#
# Reference numbers, full navtest (12146 tokens), for
# /data/navsim/VAR/exp/var/train_stage2/08.11_18.15/lightning_logs/version_2/checkpoints/last.ckpt:
#   eta=0    0.940660   <- beat this and Stage 3 is a net gain
#   eta=1.0  0.939713   <- beat this and Stage 3 learned something on its own distribution
# Measured so far:
# /data/navsim/VAR/exp/var/train_stage3_grpo/08.17_19.08/lightning_logs/version_0/checkpoints/last.ckpt
# at eta=1.0 scores 0.941843, i.e. both.
#
# AGENT is chainflow_vla_stage2 on purpose, NOT the stage3 config. The two checkpoints have
# identical state_dict key sets (843 keys, no shape mismatch): GRPO adds no parameters, because the
# BC reference decoder is held in a plain list so nn.Module never registers it. And the only
# eval-relevant difference between the two agent configs is `ddim_sampling_eta`, which this script
# sets explicitly. Routing through stage2 therefore makes the Stage 2 / Stage 3 comparison
# config-identical by construction -- any delta is attributable to the weights -- and it avoids the
# stage3 config's `grpo.enabled && eta <= 0` guard firing on an ETA=0 run
# (/data/navsim/VAR/navsim/agents/chainflow_vla/decoders/decoder_traj/dit.py:218).
# Second reason not to switch it: the stage3 config now also pins `ddim_eval_sampling_eta: 0.0`, so
# routing through it would make ETA a silent no-op rather than an error.
#
# eta>0 draws every DDIM step with torch.randn_like off the *global* RNG
# (navsim/agents/chainflow_vla/decoders/decoder_traj/dit.py:709), which diffusion_eval_noise_seed
# does not pin -- that seed only fixes x_T, and it fixes it per token
# (navsim/agents/chainflow_vla/utils/sampling.py:70). So an eta=1 score depends on how the tokens
# were sharded across ranks, and tools/run_eval_stage2.sh takes that from `nvidia-smi -L | wc -l`,
# i.e. from whatever pod it landed on. Measured on 08.17_19.08 epoch=02, identical weights:
# 6 shards 0.942971, 8 shards 0.941797 -- a 0.00117 swing. Re-running at the SAME shard count does
# not resample it, it reproduces bit-identically, so repeating an eta=1 eval cannot estimate its own
# noise.
#
# Resolution limit, independent of eta: the paired standard error of a navtest mean difference is
# ~0.0010 (12146 tokens, per-token score std 0.155, and two checkpoints disagree on ~46% of tokens).
# A delta under ~0.002 is not readable off this benchmark.
set -euo pipefail

# ---- edit me -------------------------------------------------------------------------
# CHECKPOINT="${CHECKPOINT:-/data/navsim/VAR/exp/var/train_stage3_grpo/08.21_21.14/lightning_logs/version_0/checkpoints/epoch-epoch=03-step-step=8604.ckpt}"
CHECKPOINT="${CHECKPOINT:-/data/navsim/VAR/exp/var/train_stage3_grpo/08.21_21.14/lightning_logs/version_0/checkpoints/epoch-epoch=04-step-step=10755.ckpt}"
# CHECKPOINT="${CHECKPOINT:-/data/navsim/VAR/exp/var/train_stage3_grpo/08.21_21.14/lightning_logs/version_0/checkpoints/epoch-epoch=05-step-step=12906.ckpt}"
# CHECKPOINT="${CHECKPOINT:-/data/navsim/VAR/exp/var/train_stage3_grpo/08.21_21.14/lightning_logs/version_0/checkpoints/epoch-epoch=02-step-step=6453.ckpt}"
# --------------------------------------------------------------------------------------

if [[ ! -s "${CHECKPOINT}" ]]; then
  echo "CHECKPOINT does not exist or is empty: ${CHECKPOINT}" >&2
  exit 1
fi

ETA="${ETA:-0}"
eta_tag="eta${ETA//./_}"

# `+` prefix is required: /data/navsim/VAR/navsim/planning/script/config/common/agent/chainflow_vla_stage2.yaml
# has no ddim_sampling_eta key and Hydra struct mode refuses to add one without it.
# /data/navsim/VAR/navsim/agents/chainflow_vla/decoders/decoder_traj/dit.py:198 defaults the
# attribute to 0.0, which is what every pre-Stage-3 number was measured at.
overrides="+agent.config.ddim_sampling_eta=${ETA}"
if [[ -n "${EVAL_EXTRA_OVERRIDES:-}" ]]; then
  overrides="${overrides} ${EVAL_EXTRA_OVERRIDES}"
fi

# The default output dir is derived from the checkpoint path alone and drops both the run timestamp
# and EXPERIMENT_NAME: anything under
# /data/navsim/VAR/exp/var/train_stage3_grpo/<run>/lightning_logs/... lands in
# /data/navsim/VAR/exp/var/train_stage3_grpo/eval/last. So every run's `last.ckpt`, at every eta,
# would pile CSVs into one folder distinguishable only by file timestamp. Pin it here, keeping
# run + eta + epoch.
if [[ -z "${OUTPUT_DIR:-}" ]]; then
  ckpt_tag="$(basename "${CHECKPOINT}" .ckpt)"
  ckpt_tag="${ckpt_tag//=/-}"
  if [[ "${CHECKPOINT}" == */lightning_logs/* ]]; then
    OUTPUT_DIR="${CHECKPOINT%%/lightning_logs/*}/eval_${eta_tag}/${ckpt_tag}"
  else
    OUTPUT_DIR="$(dirname "${CHECKPOINT}")/eval_${eta_tag}/${ckpt_tag}"
  fi
fi

echo "[eval_stage3] checkpoint = ${CHECKPOINT}"
echo "[eval_stage3] eta        = ${ETA}"
echo "[eval_stage3] output_dir = ${OUTPUT_DIR}"

AGENT=chainflow_vla_stage2 \
EXPERIMENT_NAME="${EXPERIMENT_NAME:-navtest_stage3_${eta_tag}}" \
CHECKPOINT="${CHECKPOINT}" \
EVAL_EXTRA_OVERRIDES="${overrides}" \
OUTPUT_DIR="${OUTPUT_DIR}" \
  bash /data/navsim/VAR/tools/run_eval_stage2.sh
