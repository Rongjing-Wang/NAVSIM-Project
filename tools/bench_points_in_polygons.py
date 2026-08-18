# ------------------------------------------------------------------------
# Copyright (c) 2026 AFARI-Model. All Rights Reserved.
# ------------------------------------------------------------------------
"""Benchmarks candidate `points_in_polygons` implementations on real metric caches.

`_calculate_ego_area` is 119 ms of the 270 ms score phase, and it is one call to
PDMDrivableMap.points_in_polygons: 160 map polygons x 13120 ego points = 2.1M point-in-polygon
tests at ~57 ns each. A vectorized-STRtree rewrite was tried and was 6.4x SLOWER, because
`shapely.vectorized.contains` already builds a GEOS prepared geometry per polygon (an edge index),
while the str-tree indexes the point side and loses that preparation.

So the primitive has to be measured, not reasoned about. Every variant is checked with
`np.array_equal` against the current implementation before it is timed -- a faster wrong answer is
worthless here.

    python tools/bench_points_in_polygons.py --samples 8
"""

from __future__ import annotations

import argparse
import lzma
import os
import pickle
import statistics
import time
from pathlib import Path

import numpy as np
import shapely
import shapely.vectorized


def current(geometries, points):
    """Verbatim pdm_occupancy_map.points_in_polygons, as the reference answer."""
    flat = points.reshape(-1, 2)
    output = np.zeros((len(geometries), len(flat)), dtype=bool)
    for i, polygon in enumerate(geometries):
        output[i] = shapely.vectorized.contains(polygon, flat[:, 0], flat[:, 1])
    return output.reshape((len(geometries),) + points.shape[:-1])


def aabb_mask(bounds, flat):
    """A point inside a polygon always lies within the polygon's bounds, so this prefilter cannot
    drop a true hit. Inclusive on all four sides so boundary-touching floats survive it."""
    return (
        (flat[None, :, 0] >= bounds[:, 0, None])
        & (flat[None, :, 1] >= bounds[:, 1, None])
        & (flat[None, :, 0] <= bounds[:, 2, None])
        & (flat[None, :, 1] <= bounds[:, 3, None])
    )


def aabb_loop(geometries, points):
    """AABB prefilter, then the existing prepared-contains call on the surviving points only."""
    flat = points.reshape(-1, 2)
    bounds = shapely.bounds(np.asarray(geometries, dtype=object))
    candidates = aabb_mask(bounds, flat)

    output = np.zeros((len(geometries), len(flat)), dtype=bool)
    for i, polygon in enumerate(geometries):
        keep = candidates[i]
        if not keep.any():
            continue
        subset = flat[keep]
        output[i, keep] = shapely.vectorized.contains(polygon, subset[:, 0], subset[:, 1])
    return output.reshape((len(geometries),) + points.shape[:-1])


def aabb_prepared(geometries, points):
    """AABB prefilter, then one `contains_xy` over the flat candidate pairs.

    `shapely.prepare` is idempotent and caches the same edge index `shapely.vectorized.contains`
    builds per call, so this pays for it once per map instead of once per call.
    """
    flat = points.reshape(-1, 2)
    polygons = np.asarray(geometries, dtype=object)
    shapely.prepare(polygons)
    bounds = shapely.bounds(polygons)

    polygon_idcs, point_idcs = np.nonzero(aabb_mask(bounds, flat))
    output = np.zeros((len(geometries), len(flat)), dtype=bool)
    output[polygon_idcs, point_idcs] = shapely.contains_xy(
        polygons[polygon_idcs], flat[point_idcs, 0], flat[point_idcs, 1]
    )
    return output.reshape((len(geometries),) + points.shape[:-1])


VARIANTS = {"current": current, "aabb_loop": aabb_loop, "aabb_prepared": aabb_prepared}


def ego_points(cache, n_proposals: int, n_horizon: int, seed: int) -> np.ndarray:
    """Stands in for `_ego_coords`: (n_proposals, n_horizon, 5, 2) corners plus centre, spread over
    the same footprint the simulated proposals cover so the AABB selectivity is realistic."""
    rng = np.random.default_rng(seed)
    origin = np.asarray(cache.ego_state.rear_axle.array, dtype=np.float64)[:2]
    centre = origin[None, None, :] + np.stack(
        [
            np.cumsum(rng.uniform(0.0, 1.2, (n_proposals, n_horizon)), axis=-1),
            np.cumsum(rng.uniform(-0.3, 0.3, (n_proposals, n_horizon)), axis=-1),
        ],
        axis=-1,
    )
    offsets = np.array([[2.3, 1.1], [2.3, -1.1], [-2.3, -1.1], [-2.3, 1.1], [0.0, 0.0]])
    return centre[:, :, None, :] + offsets[None, None, :, :]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--proposals", type=int, default=64)
    parser.add_argument("--horizon", type=int, default=41)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from navsim.common.dataloader import MetricCacheLoader

    root = os.getenv("NAVSIM_METRIC_CACHE_ROOT")
    if root is None:
        raise RuntimeError("NAVSIM_METRIC_CACHE_ROOT must be set (source tools/env.sh)")
    paths = list(MetricCacheLoader(Path(root) / "ipad_metric_cache").metric_cache_paths.values())
    stride = max(1, len(paths) // args.samples)

    timings: dict[str, list[float]] = {name: [] for name in VARIANTS}
    selectivity, sizes = [], []
    for path in paths[: args.samples * stride : stride]:
        with lzma.open(path, "rb") as handle:
            cache = pickle.load(handle)
        geometries = cache.drivable_area_map._geometries
        points = ego_points(cache, args.proposals, args.horizon, args.seed)

        reference = current(geometries, points)
        sizes.append((len(geometries), points[..., 0].size))
        bounds = shapely.bounds(np.asarray(geometries, dtype=object))
        selectivity.append(aabb_mask(bounds, points.reshape(-1, 2)).mean())

        for name, fn in VARIANTS.items():
            result = fn(geometries, points)
            if not np.array_equal(result, reference):
                print(f"MISMATCH: {name} disagrees with current on {path.parent.name}")
                return 1
            best = float("inf")
            for _ in range(args.repeats):
                clock = time.perf_counter()
                fn(geometries, points)
                best = min(best, time.perf_counter() - clock)
            timings[name].append(best)

    polygons = statistics.mean(n for n, _ in sizes)
    n_points = statistics.mean(p for _, p in sizes)
    print(f"{args.samples} samples, mean {polygons:.0f} polygons x {n_points:.0f} points "
          f"= {polygons * n_points / 1e6:.2f}M pairs")
    print(f"AABB prefilter keeps {statistics.mean(selectivity) * 100:.2f}% of pairs "
          f"(worst {max(selectivity) * 100:.2f}%)")
    print()
    baseline = statistics.mean(timings["current"])
    print(f"{'variant':>16} {'mean ms':>9} {'speedup':>8}")
    for name in VARIANTS:
        mean = statistics.mean(timings[name])
        print(f"{name:>16} {mean * 1e3:>9.1f} {baseline / mean:>7.2f}x")
    print()
    print("all variants bit-identical to current")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
