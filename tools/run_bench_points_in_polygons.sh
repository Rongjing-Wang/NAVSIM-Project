#!/usr/bin/env bash
# Measures candidate points_in_polygons implementations -- see tools/bench_points_in_polygons.py.
#
#   bash tools/run_bench_points_in_polygons.sh
set -euo pipefail

REPO=/data/navsim/ChainFlow-VLA
cd "${REPO}"
source tools/env.sh

/data/conda/envs/chainflow-vla/bin/python tools/bench_points_in_polygons.py \
  --samples "${SAMPLES:-8}" --proposals "${PROPOSALS:-64}" --repeats "${REPEATS:-3}" \
  2>&1 | tee "${REPO}/exp/bench_points_in_polygons.log"
exit "${PIPESTATUS[0]}"
