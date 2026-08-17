# ------------------------------------------------------------------------
# Copyright (c) 2026 AFARI-Model. All Rights Reserved.
# ------------------------------------------------------------------------
"""Golden-reference harness for PDM scoring: dump once, then prove every rewrite is bit-identical.

Every optimization of the scorer is only worth landing if it provably does not move a score. A
previous change to proposal-block merging looked correct and shifted final_score by 0.28, because
the fork's `_aggregate_scores` normalizes progress per-proposal while upstream normalizes across
proposals. That class of bug is invisible to timing benchmarks, so it needs a bit-exactness gate.

    python tools/check_score_equivalence.py --dump            # once, on the unmodified scorer
    python tools/check_score_equivalence.py --check           # after every rewrite
    python tools/check_score_equivalence.py --check --backend torch_cuda   # the torch port

Proposals come from two generators. The forward-cumsum one exercises the common path but almost
never collides or leaves the drivable area, so half the proposals are deliberately hostile (large
lateral excursions, zero-motion, reverse) to reach the collision, TTC and off-road branches.
"""

from __future__ import annotations

import argparse
import lzma
import os
import pickle
import zlib
from pathlib import Path

import numpy as np

ARRAY_NAMES = ("scores", "key_agent_corners", "key_agent_labels", "ego_areas")
SCORE_COLUMNS = (
    "no_at_fault_collision",
    "drivable_area_compliance",
    "ego_progress",
    "ttc",
    "comfort",
    "driving_direction",
    "final_score",
)


def make_proposals(rng, n_proposals: int, n_poses: int = 8) -> np.ndarray:
    """Half plausible forward driving, half hostile -- the hostile half is what reaches the
    collision and off-road branches at all."""
    benign = n_proposals // 2
    poses = np.zeros((n_proposals, n_poses, 3), dtype=np.float32)

    poses[:benign, :, 0] = np.cumsum(rng.uniform(0.0, 6.0, (benign, n_poses)), axis=-1)
    poses[:benign, :, 1] = np.cumsum(rng.uniform(-1.5, 1.5, (benign, n_poses)), axis=-1)
    poses[:benign, :, 2] = rng.uniform(-0.3, 0.3, (benign, n_poses))

    hostile = n_proposals - benign
    # Lateral sweeps up to ~8 m leave the lane and the drivable area; the speed multiplier reaches
    # zero so standstill and reverse proposals are represented too.
    speed = rng.uniform(-1.0, 12.0, (hostile, 1))
    lateral = rng.uniform(-8.0, 8.0, (hostile, 1))
    ramp = np.linspace(0.0, 1.0, n_poses)[None, :]
    poses[benign:, :, 0] = speed * ramp * n_poses * 0.1 * 10.0
    poses[benign:, :, 1] = lateral * ramp**2
    poses[benign:, :, 2] = rng.uniform(-0.8, 0.8, (hostile, 1)) * ramp

    return poses


def token_paths(root: Path, samples: int) -> list[tuple[str, Path]]:
    from navsim.common.dataloader import MetricCacheLoader

    paths = MetricCacheLoader(root / "ipad_metric_cache").metric_cache_paths
    items = sorted(paths.items())
    stride = max(1, len(items) // samples)
    return items[: samples * stride : stride]


def scan_pathological(root: Path, samples: int) -> list[str]:
    """Finds tokens whose cache is degenerate, so the golden set covers the NaN paths instead of
    only the healthy majority. run_training_full.py:27-32 suppresses an invalid-value warning from
    line_locate_point, which is direct evidence these exist."""
    found = []
    for token, path in token_paths(root, samples):
        with lzma.open(path, "rb") as handle:
            cache = pickle.load(handle)
        centerline = getattr(cache.centerline, "linestring", cache.centerline)
        reasons = []
        if not np.isfinite(np.asarray(cache.pdm_progress, dtype=np.float64)).all():
            reasons.append("nan_pdm_progress")
        if len(centerline.coords) < 2 or centerline.length <= 0.0:
            reasons.append("degenerate_centerline")
        if not any(len(o.tokens) for o in cache.observation._occupancy_maps):
            reasons.append("empty_observation")
        if len(cache.drivable_area_map._geometries) == 0:
            reasons.append("empty_drivable_area")
        if reasons:
            found.append(token)
            print(f"{token} {','.join(reasons)}")
    return found


def evaluate(paths: list[tuple[str, Path]], n_proposals: int, seed: int, backend: str) -> dict[str, dict]:
    if backend == "numpy":
        from navsim.agents.chainflow_vla.utils.pdm_score import get_sub_score

        def score(path, poses):
            return get_sub_score(path, poses, False)
    else:
        import torch

        from navsim.agents.chainflow_vla.utils.pdm_score_torch import get_sub_score_torch

        device = torch.device("cpu" if backend == "torch_cpu" else "cuda")
        # 16-mixed is on in training; inheriting fp16 here would be a silent correctness disaster.
        def score(path, poses):
            with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
                return get_sub_score_torch(path, poses, False, device=device)

    results = {}
    for token, path in paths:
        # Per-token RNG so adding or reordering tokens cannot change another token's proposals.
        # crc32, not hash(): str hashing is salted per process, so hash() would hand the check run
        # different proposals than the dump run.
        rng = np.random.default_rng([seed, zlib.crc32(token.encode())])
        poses = make_proposals(rng, n_proposals)
        scores, corners, labels, ego_areas = score(path, poses)
        results[token] = {
            "scores": scores,
            "key_agent_corners": corners,
            "key_agent_labels": labels,
            "ego_areas": ego_areas,
        }
    return results


def dump(results: dict[str, dict], golden: Path) -> None:
    golden.mkdir(parents=True, exist_ok=True)
    for token, arrays in results.items():
        np.savez_compressed(golden / f"{token}.npz", **arrays)
    print(f"wrote {len(results)} golden files to {golden}")


def _corner_report(new: np.ndarray, old: np.ndarray, labels: np.ndarray) -> tuple[float, float, int]:
    """Splits the ``key_agent_corners`` delta into the entries that mean something and the rest.

    Entries with ``key_agent_labels == False`` are never filled with an agent, so they hold the
    rotated negated rear axle -- a UTM-magnitude number (~4.3e6) whose float64 ulp is 9.3e-10. A
    1-ulp disagreement in cos/sin therefore shows up there ~65000x larger than on a real corner
    (~76 m, ulp 1.4e-14), which makes the overall max useless as a gate. compute_score casts this
    array to float32 before the loss sees it, so the third number is the one that decides whether
    training is affected at all.
    """
    mask = np.broadcast_to(labels[..., None, None], new.shape)
    delta = np.abs(new - old)
    real = float(delta[mask].max()) if mask.any() else 0.0
    padding = float(delta[~mask].max()) if (~mask).any() else 0.0
    float32_mismatch = int((new.astype(np.float32) != old.astype(np.float32)).sum())
    return real, padding, float32_mismatch


def check(results: dict[str, dict], golden: Path) -> int:
    worst = {name: (0.0, None) for name in ARRAY_NAMES}
    worst_column = {name: (0.0, None) for name in SCORE_COLUMNS}
    # Counted, not just asserted: a backend that is exact in principle still has to show a zero here,
    # and one that is not exact is only landable if this number is small and reported.
    flips = {name: 0 for name in SCORE_COLUMNS}
    flips["key_agent_labels"] = 0
    flips["ego_areas"] = 0
    flips["key_agent_corners_float32"] = 0
    totals = dict.fromkeys(flips, 0)
    corner_real = corner_padding = 0.0
    failures = []

    for token, arrays in results.items():
        reference_path = golden / f"{token}.npz"
        if not reference_path.exists():
            failures.append(f"{token}: no golden file -- re-dump with the same --samples/--seed")
            continue
        with np.load(reference_path) as reference:
            for name in ARRAY_NAMES:
                new, old = arrays[name], reference[name]
                if new.shape != old.shape:
                    failures.append(f"{token}/{name}: shape {new.shape} != golden {old.shape}")
                    continue
                if new.dtype != old.dtype:
                    failures.append(f"{token}/{name}: dtype {new.dtype} != golden {old.dtype}")
                    continue
                if new.dtype == bool:
                    mismatch = int((new != old).sum())
                    if name in flips:
                        flips[name] += mismatch
                        totals[name] += new.size
                    if mismatch:
                        failures.append(f"{token}/{name}: {mismatch} boolean mismatches")
                    continue
                # NaN is a legitimate output (degenerate centerlines), so it has to match as NaN
                # rather than be smoothed away by a difference that evaluates to NaN.
                if not np.array_equal(np.isnan(new), np.isnan(old)):
                    failures.append(f"{token}/{name}: NaN pattern differs")
                    continue
                delta = np.abs(np.nan_to_num(new) - np.nan_to_num(old))
                if delta.max() > worst[name][0]:
                    worst[name] = (float(delta.max()), token)
                if name == "key_agent_corners":
                    real, padding, float32_mismatch = _corner_report(
                        new, old, reference["key_agent_labels"]
                    )
                    corner_real = max(corner_real, real)
                    corner_padding = max(corner_padding, padding)
                    flips["key_agent_corners_float32"] += float32_mismatch
                    totals["key_agent_corners_float32"] += new.size
                if name == "scores":
                    for i, column in enumerate(SCORE_COLUMNS):
                        column_max = float(delta[:, i].max())
                        if column_max > worst_column[column][0]:
                            worst_column[column] = (column_max, token)
                        flips[column] += int((delta[:, i] != 0.0).sum())
                        totals[column] += delta.shape[0]

    print(f"{'array':>20} {'max |delta|':>12}  worst token")
    for name in ARRAY_NAMES:
        value, token = worst[name]
        print(f"{name:>20} {value:>12.3e}  {token or '-'}")
    print()
    print(f"{'key_agent_corners, label=True':>32} {corner_real:>12.3e}")
    print(f"{'key_agent_corners, label=False':>32} {corner_padding:>12.3e}")
    print()
    print(f"{'score column':>26} {'max |delta|':>12}  worst token")
    for column in SCORE_COLUMNS:
        value, token = worst_column[column]
        print(f"{column:>26} {value:>12.3e}  {token or '-'}")
    print()
    print(f"{'quantity':>26} {'flips':>12} {'rate':>10}")
    for name, count in flips.items():
        total = max(1, totals[name])
        print(f"{name:>26} {count:>12} {count / total:>10.2e}")

    if failures:
        print()
        print(f"FAIL: {len(failures)} problems")
        for line in failures[:20]:
            print(f"  {line}")
        return 1

    # key_agent_corners is gated after the float32 cast compute_score applies, not before it: the
    # float64 array carries the rotated rear axle in UTM coordinates, where 1 ulp is 9.3e-10, and
    # demanding bit-exactness on a value nothing reads would reject a port whose every score,
    # label and ego_area is identical. Everything else still has to be exactly zero.
    nonzero = [n for n in ARRAY_NAMES if n != "key_agent_corners" and worst[n][0] > 0.0]
    if flips["key_agent_corners_float32"]:
        nonzero.append("key_agent_corners (float32)")
    if nonzero:
        print()
        print(f"FAIL: not bit-exact in {', '.join(nonzero)}")
        return 1

    print()
    print(f"OK: {len(results)} tokens bit-exact (key_agent_corners as float32)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--proposals", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--golden", type=Path,
                        default=Path("/data/navsim/ChainFlow-VLA/exp/score_golden"))
    parser.add_argument("--backend", choices=("numpy", "torch_cpu", "torch_cuda"), default="numpy")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dump", action="store_true")
    group.add_argument("--check", action="store_true")
    group.add_argument("--scan-pathological", action="store_true")
    args = parser.parse_args()

    root = os.getenv("NAVSIM_METRIC_CACHE_ROOT")
    if root is None:
        raise RuntimeError("NAVSIM_METRIC_CACHE_ROOT must be set (source tools/env.sh)")

    if args.scan_pathological:
        found = scan_pathological(Path(root), args.samples)
        print(f"{len(found)} pathological tokens in {args.samples} scanned")
        return 0

    paths = token_paths(Path(root), args.samples)
    results = evaluate(paths, args.proposals, args.seed, args.backend)

    nan_tokens = [t for t, a in results.items() if not np.isfinite(a["scores"]).all()]
    if nan_tokens:
        print(f"note: {len(nan_tokens)} tokens produce non-finite scores "
              f"(e.g. {nan_tokens[0]}) -- this is expected and must be reproduced, not fixed")

    if args.dump:
        if args.backend != "numpy":
            raise RuntimeError("--dump must run on the numpy scorer; the golden is the reference.")
        dump(results, args.golden)
        return 0
    return check(results, args.golden)


if __name__ == "__main__":
    raise SystemExit(main())
