#!/usr/bin/env bash
# Environment for ChainFlow-VLA. Source this inside the rlaunch pod:
#   source tools/env.sh
#
# /mnt/tf-mdriver-jfs is a read-only data source -- everything we produce stays
# on the local /data volume under exp/.

export NAVSIM_DEVKIT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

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

echo "OPENSCENE_DATA_ROOT     = ${OPENSCENE_DATA_ROOT}"
echo "NUPLAN_MAPS_ROOT        = ${NUPLAN_MAPS_ROOT}"
echo "NAVSIM_EXP_ROOT         = ${NAVSIM_EXP_ROOT}"
echo "NAVSIM_METRIC_CACHE_ROOT= ${NAVSIM_METRIC_CACHE_ROOT}"
