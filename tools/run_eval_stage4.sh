#!/usr/bin/env bash
# VAR Stage 4 eval: PDM score of a selector fine-tune checkpoint on navtest.
#
#   bash /data/navsim/VAR/tools/run_eval_stage4.sh                       # CHECKPOINT below
#   CHECKPOINT=.../best-epoch-epoch=02-....ckpt bash tools/run_eval_stage4.sh
#   MAX_SCENES=20 bash /data/navsim/VAR/tools/run_eval_stage4.sh         # smoke test
#
# A separate script from run_eval_stage3.sh for one reason, and it is not cosmetic: that script pins
# AGENT=chainflow_vla_stage2, whose ScoreDecoder builds no `rl_residual_head`. Loading a Stage 4
# checkpoint through it with strict=False would silently drop the only tensor this stage trained and
# reproduce the init's score exactly -- a null result that looks like a measurement. This routes
# through the stage4 agent so the head is built and loaded.
#
# No eta override. The stage4 config carries no ddim_sampling_eta key, so it defaults to 0.0
# (dit.py:198): the deterministic, shard-independent sampler that every pre-Stage-3 number was
# measured at, and the same pool the head was trained to re-rank. There is nothing to choose here.
#
# Reference numbers, full navtest (12146 tokens):
#   0.948468   the released Stage 2, i.e. this stage's init -- beat this or the stage did nothing
#   0.940660   VAR's own Stage 2 last.ckpt, for context
# Resolution limit: the paired standard error of a navtest mean difference is ~0.0010, so a delta
# under ~0.002 needs the paired per-token t-test, not eyeballing.
#
# Wiring check. The head's last layer is zero-initialised and absent from a Stage 2 checkpoint, so
# pointing this at the INIT must reproduce the init's score to the last digit:
#   CHECKPOINT=/data/navsim/ChainFlow-VLA/weights/stage_2/stage2_navtrainval_9485.ckpt \
#     bash tools/run_eval_stage4.sh          # must print 0.948468
# Anything else means the residual is not zero at init, or the load is dropping trunk weights.
set -euo pipefail

# ---- edit me -------------------------------------------------------------------------
CHECKPOINT="${CHECKPOINT:-/data/navsim/VAR/exp/var/train_stage4_rl/08.20_23.43/lightning_logs/version_0/checkpoints/epoch-epoch=02-step-step=4839.ckpt}"
# RESIDUAL_BOUND has to match the run that produced the checkpoint: it is a forward-pass constant,
# not a stored weight, so a mismatch silently rescales every correction the head learned. The value
# used is recorded in <run>/code/hydra/overrides.yaml as agent.config.rl_residual_bound.
RESIDUAL_BOUND="${RESIDUAL_BOUND:-0.05}"
# --------------------------------------------------------------------------------------

if [[ ! -s "${CHECKPOINT}" ]]; then
  echo "CHECKPOINT does not exist or is empty: ${CHECKPOINT}" >&2
  exit 1
fi

# scripts/evaluation/run_chainflow_vla_pdm_score_evaluation.sh hardcodes
# `++agent.checkpoint_strict_load=true`, and it is right to: for eval, a silently partial load is
# exactly the failure you cannot see in the resulting score. But this stage's model has 4 tensors
# that a Stage 2 checkpoint cannot have, so the wiring check -- scoring the Stage 2 init through this
# agent -- hits `Strict checkpoint load failed: missing=4, unexpected=0` and dies.
#
# So decide it from the checkpoint rather than from a flag. A real Stage 4 checkpoint carries
# rl_residual_head and must load strictly; a Stage 2 init cannot, and the 4 keys it is missing are
# precisely the head, which is zero-initialised. Relaxing strict is normally how a dropped trunk goes
# unnoticed, and here it does not: the head contributes exactly 0 at init, so a correct load has to
# reproduce the init's own score to the last digit and a partial one collapses it. The score equality
# is the check. `Pretrained load summary: loaded=, missing=, unexpected=` in the log is the detail.
strict=true
head_keys="$(
  /data/conda/envs/VAR/bin/python - "${CHECKPOINT}" <<'PY'
import warnings

warnings.filterwarnings("ignore")
import sys

import torch

ck = torch.load(sys.argv[1], map_location="cpu")
sd = ck.get("state_dict", ck)
print(sum(1 for k in sd if "rl_residual_head" in k))
PY
)"
if [[ "${head_keys}" == "0" ]]; then
  strict=false
  echo "[eval_stage4] no rl_residual_head in the checkpoint -> this is a Stage 2 init, not a Stage 4"
  echo "[eval_stage4] result. Loading with strict=false; the head is zero-initialised, so the score"
  echo "[eval_stage4] must come out EXACTLY equal to the init's own (0.948468 for the released S2)."
elif [[ "${head_keys}" != "4" ]]; then
  echo "checkpoint has ${head_keys} rl_residual_head tensors, expected 4." >&2
  exit 1
fi

overrides="agent.config.rl_residual_bound=${RESIDUAL_BOUND}"
# Appended after the inner script's own `++agent.checkpoint_strict_load=true`; hydra lets the last
# value for a key win.
overrides="${overrides} ++agent.checkpoint_strict_load=${strict}"
if [[ -n "${EVAL_EXTRA_OVERRIDES:-}" ]]; then
  overrides="${overrides} ${EVAL_EXTRA_OVERRIDES}"
fi

# The default output dir is derived from the checkpoint path alone and drops the run timestamp, so
# every run's last.ckpt would pile CSVs into one folder distinguishable only by file mtime. And for a
# checkpoint outside VAR's exp tree -- the released Stage 2 lives in the ChainFlow-VLA repo -- the
# derived path would write VAR's results into that repo's weights directory. Keep both cases here.
if [[ -z "${OUTPUT_DIR:-}" ]]; then
  ckpt_tag="$(basename "${CHECKPOINT}" .ckpt)"
  ckpt_tag="${ckpt_tag//=/-}"
  if [[ "${CHECKPOINT}" == /data/navsim/VAR/exp/*/lightning_logs/* ]]; then
    OUTPUT_DIR="${CHECKPOINT%%/lightning_logs/*}/eval_stage4/${ckpt_tag}"
  else
    OUTPUT_DIR="/data/navsim/VAR/exp/var/navtest_stage4/${ckpt_tag}"
  fi
fi

echo "[eval_stage4] checkpoint     = ${CHECKPOINT}"
echo "[eval_stage4] residual bound = ${RESIDUAL_BOUND}"
echo "[eval_stage4] strict load    = ${strict}"
echo "[eval_stage4] output_dir     = ${OUTPUT_DIR}"

AGENT=chainflow_vla_stage4_rl \
EXPERIMENT_NAME="${EXPERIMENT_NAME:-navtest_stage4}" \
CHECKPOINT="${CHECKPOINT}" \
EVAL_EXTRA_OVERRIDES="${overrides}" \
OUTPUT_DIR="${OUTPUT_DIR}" \
  bash /data/navsim/VAR/tools/run_eval_stage2.sh
