#!/usr/bin/env bash
# Environment for ChainFlow-VLA. Source this inside the rlaunch pod:
#   source tools/env.sh
#
# /mnt/tf-mdriver-jfs is a read-only data source -- everything we produce stays
# on the local /data volume under exp/.

export NAVSIM_DEVKIT_ROOT=/data/navsim/VAR

JFS=/mnt/tf-mdriver-jfs
export OPENSCENE_DATA_ROOT="${JFS}/sdagent-shard-bj-baiducloud/openscene-v1.1"

# Maps CANNOT live on the juicefs mount: they are SQLite/GPKG files, and FUSE
# gives "disk I/O error" on the locking sqlite needs. GPKGMapsDB also mkdirs
# .maplocks inside map_root, so the dir must be writable.
export NUPLAN_MAPS_ROOT=/data/navsim/dataset/maps_tmp/nuplan-maps-v1.0

# Everything we generate: checkpoints, pdm score csvs, submission pickles, caches.
export NAVSIM_EXP_ROOT="${NAVSIM_DEVKIT_ROOT}/exp"

# Training reads ${NAVSIM_METRIC_CACHE_ROOT}/ipad_metric_cache (103288 tokens) --
# the only navtrain metric cache carrying pdm_progress, which the training scorer
# requires. Eval takes metric_cache_path= on the CLI instead.
export NAVSIM_METRIC_CACHE_ROOT="${JFS}/dataset/navsim/baseline"

export HF_ENDPOINT=https://hf-mirror.com

# Training progress goes through print() on stdout, and the run_train_*.sh wrappers
# pipe stdout into tee. Python block-buffers a pipe, so without this the progress
# lines sit in an 8KB buffer for hours while unbuffered stderr (ray warnings) is
# all that shows up in the log.
export PYTHONUNBUFFERED=1

mkdir -p "${NAVSIM_EXP_ROOT}"

# How many GPUs to run on, resolved the way Lightning resolves it. `nvidia-smi -L` lists what
# the driver exposes, which inside a pod can be more than the CUDA runtime is allowed to open;
# pl.Trainer checks torch.cuda.device_count() instead, and the disagreement is what produces
#   You requested gpu: [0,1,2,3,4,5,6,7]  But your machine only has: [0,1,2,3,4,5]
# after the dataset scan has already run. So ask torch first, and only fall back when it cannot
# be reached. Count on stdout, notes on stderr, so `n="$(resolve_gpu_count)"` works.
#
# An explicit GPUS_PER_NODE is honoured but never allowed to exceed what is visible: too large
# fails here with a readable message instead of minutes later inside Lightning.
resolve_gpu_count() {
  local py="${PYTHON:-${PYTHON_BIN:-}}"
  local available=""

  if [[ -n "${py}" && -x "${py}" ]]; then
    available="$("${py}" -c 'import torch; print(torch.cuda.device_count())' 2>/dev/null || true)"
  fi
  if [[ ! "${available}" =~ ^[1-9][0-9]*$ && -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    available="$(tr ',' '\n' <<<"${CUDA_VISIBLE_DEVICES}" | grep -c '[0-9]' || true)"
  fi
  if [[ ! "${available}" =~ ^[1-9][0-9]*$ ]]; then
    available="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU' || true)"
  fi
  if [[ ! "${available}" =~ ^[1-9][0-9]*$ ]]; then
    echo "no GPU visible: torch.cuda.device_count() is 0 and nvidia-smi lists none." >&2
    return 1
  fi

  if [[ -n "${GPUS_PER_NODE:-}" ]]; then
    if [[ ! "${GPUS_PER_NODE}" =~ ^[1-9][0-9]*$ ]]; then
      echo "GPUS_PER_NODE must be a positive integer, got '${GPUS_PER_NODE}'." >&2
      return 1
    fi
    if (( GPUS_PER_NODE > available )); then
      echo "GPUS_PER_NODE=${GPUS_PER_NODE} but CUDA can only see ${available} GPU(s)." >&2
      echo "Unset GPUS_PER_NODE to use all ${available}, or request a larger pod." >&2
      return 1
    fi
    if (( GPUS_PER_NODE < available )); then
      echo "[gpu] using ${GPUS_PER_NODE} of ${available} visible GPUs (GPUS_PER_NODE)" >&2
    fi
    echo "${GPUS_PER_NODE}"
    return 0
  fi
  echo "${available}"
}

echo "OPENSCENE_DATA_ROOT     = ${OPENSCENE_DATA_ROOT}"
echo "NUPLAN_MAPS_ROOT        = ${NUPLAN_MAPS_ROOT}"
echo "NAVSIM_EXP_ROOT         = ${NAVSIM_EXP_ROOT}"
echo "NAVSIM_METRIC_CACHE_ROOT= ${NAVSIM_METRIC_CACHE_ROOT}"
