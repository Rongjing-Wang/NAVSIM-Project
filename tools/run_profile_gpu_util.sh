#!/usr/bin/env bash
# Decides whether stage2 is bound by the dataloader or by the GPU, from a single shell --
# no second window needed.
#
# Samples GPU utilisation in the background while running a short real stage2 training run,
# then reports the distribution.
#
# WHY THIS PINS CPUS. Three pod shapes are in play and they have different cores-per-GPU:
#
#   baseline (measured)  8 GPU / 48 CPU =  6 cores/GPU   <- where 92 min/epoch came from
#   target (full run)    8 GPU / 72 CPU =  9 cores/GPU   <- what the conclusion must be about
#   validation (now)     2 GPU / 30 CPU = 15 cores/GPU   <- where we measure
#
# Measured unpinned, the validation pod is 1.7x CPU-richer per GPU than the target and would
# systematically *understate* any dataloader bottleneck -- it would say "compute-bound, stop
# optimizing" about a run that is input-bound on the target. So the run is pinned to
# CORES_PER_GPU x visible GPUs, defaulting to the target's 9.
#
# COROLLARY, AND IT IS A TRAP: the target pod has 9 cores/GPU against the baseline's 6, so the
# full run will beat 92 min/epoch *with no code change at all* if the run is input-bound. Do
# not credit an optimization for that. The only honest comparison is before-vs-after on this
# same validation pod at the same CORES_PER_GPU.
#
# Set CORES_PER_GPU to whatever the *target* pod will have per GPU, not this one.
#
# Interpretation of the result:
#   utilisation >= 90%   compute-bound. The GPU is the wall. Dataloader work (uint8 image
#                        cache, bf16 VLM cache, more workers) buys nothing; the lever is the
#                        model -- the ViT sees 3936 patches per camera x 4 cameras.
#   utilisation 50-90%   mixed. Both sides matter; the dataloader fix is worth roughly the
#                        idle fraction.
#   utilisation < 50%    input-bound. The workers cannot keep up and the cache/worker fixes
#                        are the whole story.
#
# Step time is comparable across pod sizes -- each rank always processes batch_size=6 per
# dataloader batch, so 2.57 s/step is the target regardless of GPU count. Only *epoch* time
# scales: on 2 GPUs an epoch is 8607 batches, about 6.1 h.
#
# WHAT 2 GPUS CANNOT PROVE: JuiceFS bandwidth is per-pod and does not scale with GPU count.
# At baseline the VLM cache read was ~163 MB/s across 8 ranks; on 2 ranks it is ~41 MB/s. If
# the mount saturates somewhere between, this validation will never see it and the full run
# will be slower than predicted. Nothing here can rule that out.
#
# Read the steady-state numbers, not the mean: the first steps include cudnn autotuning, the
# VLM cache cold read and worker spin-up. The script drops the warmup window for you.
#
#   bash tools/run_profile_gpu_util.sh                  # 100 steps, 9 cores/GPU
#   CORES_PER_GPU=0 bash tools/run_profile_gpu_util.sh  # no pinning, use the whole pod
#   MAX_STEPS=200 bash tools/run_profile_gpu_util.sh
set -euo pipefail

REPO=/data/navsim/ChainFlow-VLA
PYTHON=/data/conda/envs/chainflow-vla/bin/python

cd "${REPO}"

MAX_STEPS="${MAX_STEPS:-100}"
WARMUP_S="${WARMUP_S:-60}"
SAMPLE_S="${SAMPLE_S:-1}"
CORES_PER_GPU="${CORES_PER_GPU:-9}"
TRACE="${REPO}/exp/gpu_util_trace.csv"

NUM_GPUS=$(nvidia-smi -L | wc -l)
TOTAL_CORES=$(nproc)

RUNNER=()
if (( CORES_PER_GPU > 0 )); then
  PIN_CORES=$(( CORES_PER_GPU * NUM_GPUS ))
  if (( PIN_CORES >= TOTAL_CORES )); then
    echo "[profile] ${PIN_CORES} cores requested but only ${TOTAL_CORES} available; not pinning"
  else
    RUNNER=(taskset -c "0-$(( PIN_CORES - 1 ))")
    echo "[profile] pinning to cores 0-$(( PIN_CORES - 1 )) (${CORES_PER_GPU}/GPU x ${NUM_GPUS} GPU)"
    echo "[profile] this pod has ${TOTAL_CORES} cores = $(( TOTAL_CORES / NUM_GPUS ))/GPU;"
    echo "[profile] masking the surplus so the result describes a ${CORES_PER_GPU}-core/GPU pod"
  fi
fi

echo "[profile] sampling GPU utilisation every ${SAMPLE_S}s into ${TRACE}"
echo "[profile] running ${MAX_STEPS} stage2 steps; discarding the first ${WARMUP_S}s as warmup"

# epoch-relative seconds, so the trace can be aligned against the warmup cutoff without
# depending on nvidia-smi's timestamp format.
: > "${TRACE}"
START=$(date +%s)
(
  while true; do
    now=$(( $(date +%s) - START ))
    nvidia-smi --query-gpu=index,utilization.gpu,utilization.memory,memory.used \
               --format=csv,noheader,nounits \
      | sed "s/^/${now},/" >> "${TRACE}"
    sleep "${SAMPLE_S}"
  done
) &
SAMPLER_PID=$!
# Kill the sampler on any exit path, including a failed training run or Ctrl-C.
trap 'kill "${SAMPLER_PID}" 2>/dev/null || true' EXIT

TRAIN_RC=0
# RESUME_DIR="" forces a fresh run. run_train_stage2.sh otherwise resumes 08.10_09.44, which
# would (a) write profiling checkpoints into the real run's directory and (b) time a resumed
# run -- resumes measure ~4% faster than fresh ones, so they are not comparable to baseline.
RESUME_DIR="" MAX_STEPS="${MAX_STEPS}" EXPERIMENT_NAME="${EXPERIMENT_NAME:-profile_gpu_util}" \
  ${RUNNER[@]+"${RUNNER[@]}"} bash tools/run_train_stage2.sh \
  || TRAIN_RC=$?

kill "${SAMPLER_PID}" 2>/dev/null || true
trap - EXIT

# A dead process reads as 0% utilisation, which the analysis below would happily call
# "INPUT-BOUND". That is a lie about a run that never produced a step, so refuse to classify.
if (( TRAIN_RC != 0 )); then
  echo
  echo "[profile] training exited ${TRAIN_RC}. NO CONCLUSION -- a crashed run samples as 0%"
  echo "[profile] utilisation, which is indistinguishable from an input-bound run."
  echo "[profile] Fix the failure and rerun. Trace kept at ${TRACE} for inspection."
  exit "${TRAIN_RC}"
fi

echo
"${PYTHON}" - "${TRACE}" "${WARMUP_S}" <<'PY'
import statistics
import sys
from collections import defaultdict

trace_path, warmup = sys.argv[1], float(sys.argv[2])
per_gpu = defaultdict(list)
mem = defaultdict(list)
with open(trace_path) as f:
    for line in f:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            elapsed, idx, util, _util_mem, used = (
                float(parts[0]), int(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            )
        except ValueError:
            continue
        if elapsed < warmup:
            continue
        per_gpu[idx].append(util)
        mem[idx].append(used)

if not per_gpu:
    raise SystemExit(
        f"no samples after the {warmup:.0f}s warmup -- the run was shorter than the warmup. "
        "Raise MAX_STEPS or lower WARMUP_S."
    )

print(f"{'gpu':>4s} {'n':>5s} {'util mean':>10s} {'p10':>6s} {'p50':>6s} {'p90':>6s} {'mem GiB':>9s}")
means = []
for idx in sorted(per_gpu):
    vals = sorted(per_gpu[idx])
    n = len(vals)
    means.append(statistics.mean(vals))
    print(
        f"{idx:4d} {n:5d} {statistics.mean(vals):10.1f} "
        f"{vals[int(0.1 * n)]:6.0f} {vals[n // 2]:6.0f} {vals[min(n - 1, int(0.9 * n))]:6.0f} "
        f"{max(mem[idx]) / 1024:9.1f}"
    )

overall = statistics.mean(means)
idle = sum(1 for vals in per_gpu.values() for v in vals if v < 50) / sum(
    len(v) for v in per_gpu.values()
)
print(f"\nmean utilisation across GPUs : {overall:.1f}%")
print(f"fraction of samples below 50%: {idle * 100:.1f}%")
print()
if overall >= 90:
    print("=> COMPUTE-BOUND. Dataloader fixes (uint8 cache, bf16 VLM, more workers) will not")
    print("   move the 2.57 s/step baseline. The lever is the model side.")
    print("   Valid for the target pod only if CORES_PER_GPU matched it.")
elif overall >= 50:
    print("=> MIXED. The dataloader fix is worth roughly the idle fraction above; the rest")
    print("   has to come from the model side.")
else:
    print("=> INPUT-BOUND. The workers cannot feed the GPUs; the uint8 image cache and the")
    print("   bf16 VLM cache are the whole story. Run tools/run_profile_dataset.sh to see")
    print("   which phase dominates.")
PY

echo
echo "[profile] full trace kept at ${TRACE} (columns: elapsed_s,gpu,util,util_mem,mem_used_MiB)"
