#!/usr/bin/env bash
# VAR Stage 3 eval: PDM score of a DiffGRPO checkpoint on navtest.
#
# Identical to the Stage 2 eval path -- same 64 proposals, same DiT, same scorer -- so this
# only pins AGENT to the stage3 config, which is what makes the strict load see the GRPO
# head. Everything else (VLM cache, metric cache, MAX_SCENES, GPUS_PER_NODE) is inherited.
#
#   CHECKPOINT=exp/var/train_stage3_grpo/<uid>/.../last.ckpt bash tools/run_eval_stage3.sh
#   MAX_SCENES=20 CHECKPOINT=... bash tools/run_eval_stage3.sh
set -euo pipefail

: "${CHECKPOINT:?Set CHECKPOINT=/path/to/stage3.ckpt}"

AGENT=chainflow_vla_stage3_grpo \
EXPERIMENT_NAME="${EXPERIMENT_NAME:-navtest_stage3_grpo}" \
CHECKPOINT="${CHECKPOINT}" \
  bash "$(dirname "${BASH_SOURCE[0]}")/run_eval_stage2.sh"
