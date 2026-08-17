#!/usr/bin/env bash
# Attributes the 2.57 s step. The `simple` pass already settled the top level, per step at the
# baseline shape (8 GPU / 48 CPU):
#
#   run_training_batch        2.629 s
#     training_step           1.782 s   <- forward + compute_loss, and compute_loss calls
#                                          compute_score, which is synchronous CPU PDM scoring
#     backward                0.719 s
#     batch_to_device         0.061 s
#     train_dataloader_next   0.057 s
#
# The last two are the point: the dataloader and the 325 MB/step host-to-device copy are both
# negligible, so prefetch fully hides them. That kills the uint8-image and bf16-VLM cache ideas
# -- they can only touch those 118 ms. The remaining question is how training_step's 1.78 s
# splits between GPU forward and the CPU scoring, which is what the `advanced` pass answers.
# plus training_step / backward / optimizer_step for the compute side.
#
#   bash tools/run_profile_step.sh                        # 100 steps, hook-level (simple)
#   PROFILER=advanced MAX_STEPS=20 bash tools/run_profile_step.sh   # function-level (cProfile)
#
# `simple` attributes the step to Lightning hooks. Use `advanced` when a hook needs splitting
# further -- it cProfiles the main process, which is what attributes training_step's 1.78 s
# between the GPU forward and the synchronous compute_score. cProfile inflates Python-heavy
# code, so read the *ranking*, not the absolute numbers, and keep MAX_STEPS small.
set -euo pipefail

REPO=/data/navsim/ChainFlow-VLA
cd "${REPO}"

PROFILER="${PROFILER:-simple}"
MAX_STEPS="${MAX_STEPS:-100}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-profile_step_${PROFILER}}"

# `+` because the composed config is struct-mode and `profiler` is not declared in
# default_training.yaml. RESUME_DIR="" forces a fresh run: run_train_stage2.sh otherwise
# resumes 08.10_09.44, which would write into the real run's directory, and a resumed run
# measures ~4% faster than a fresh one so its timings are not comparable to the baseline.
RESUME_DIR="" \
MAX_STEPS="${MAX_STEPS}" \
EXPERIMENT_NAME="${EXPERIMENT_NAME}" \
TRAIN_EXTRA_OVERRIDES="+trainer.params.profiler=${PROFILER}" \
  bash tools/run_train_stage2.sh

echo
echo "[profile] report is in exp/${EXPERIMENT_NAME}.log"
if [[ "${PROFILER}" == "simple" ]]; then
  sed -n '/Profiler Report/,$p' "${REPO}/exp/${EXPERIMENT_NAME}.log" | tail -40
else
  echo "[profile] top cumulative-time callees inside training_step:"
  sed -n '/Profile stats for: \[Strategy\]DDPStrategy.training_step/,/^$/p' \
    "${REPO}/exp/${EXPERIMENT_NAME}.log" | head -40
fi
