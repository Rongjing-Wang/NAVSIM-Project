"""
Gate before adding RL: is the training-time reward the same function as the eval metric?

The two scorers differ in exactly one line of _aggregate_scores:

    eval  (pdm_scorer.py)      max_raw_progress = np.max(raw_progress)              # over [expert, proposal]
    train (utils/pdm_score.py) max_raw_progress = np.maximum(raw_progress, pdm_progress)

Those are the same formula iff the cached scalar `pdm_progress` equals the expert row's
`progress_raw * multiplicative` that eval recomputes by simulating metric_cache.trajectory.
The training cache dropped the `trajectory` field, so nothing in the training loop can check
this. Stage 2 below checks it directly. ego_progress is ~51% of the oracle gap, so a
mismatch here means RL would optimise a different objective than the one we report.

Stage 4 needs only the training cache and counts how often the swallowed exception at
utils/pdm_score.py:158 fires, which sets TTC to 2.0 and pushes the reward above 1.

Run inside the rlaunch pod:
    bash tools/run_check_reward.sh            # 200 tokens
    NUM_TOKENS=1000 bash tools/run_check_reward.sh
"""

from __future__ import annotations

import argparse
import lzma
import os
import pickle
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from navsim.common.dataloader import MetricCacheLoader
from navsim.evaluate.pdm_score import (
    get_trajectory_as_array,
    pdm_score_all_proposals,
    transform_trajectory,
)
from navsim.common.dataclasses import Trajectory
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer as EvalScorer
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

SAMPLING = TrajectorySampling(num_poses=40, interval_length=0.1)


def build_proposal_bank(num_speeds: int = 8, num_curvatures: int = 8):
    """
    64 constant-curvature arcs in ego frame, [64, 8, 3], 8 poses at 0.5 s, plus the speed
    each row was built from. Spans standstill to 12 m/s so both branches of the progress
    normalisation are hit. The standstill rows are degenerate (all 8 poses at the origin),
    which is deliberate: it is the case shapely's line_locate_point returns NaN for.
    """
    times = np.arange(1, 9) * 0.5
    speeds = np.linspace(0.0, 12.0, num_speeds)
    poses = []
    for speed in speeds:
        for curvature in np.linspace(-0.05, 0.05, num_curvatures):
            arc_length = speed * times
            if abs(curvature) < 1e-6:
                x, y, heading = arc_length, np.zeros_like(arc_length), np.zeros_like(arc_length)
            else:
                heading = curvature * arc_length
                x = np.sin(heading) / curvature
                y = (1.0 - np.cos(heading)) / curvature
            poses.append(np.stack([x, y, heading], axis=-1))
    return np.stack(poses, axis=0), np.repeat(speeds, num_curvatures)


def install_scorer_probes() -> Dict[str, object]:
    """
    Instrument the training scorer for two silent failures.

    A NaN from centerline.project cannot be seen in the reward: NaN > threshold is False,
    so the scorer falls into the branch that hands every proposal progress = 1.0. The only
    place it is observable is _progress_raw itself.
    """
    import navsim.agents.chainflow_vla.utils.pdm_score as train_pdm

    counters: Dict[str, object] = {
        "scenes": 0,
        "ttc_failures": 0,
        "errors": [],
        "progress_scenes": 0,
        "progress_nan_scenes": 0,
        "progress_nan_rows": 0,
        "progress_all_nan_scenes": 0,
    }
    original_ttc = train_pdm.PDMScorer._calculate_ttc
    original_progress = train_pdm.PDMScorer._calculate_progress

    def counting_ttc(self):
        counters["scenes"] = int(counters["scenes"]) + 1
        try:
            original_ttc(self)
        except Exception as exc:
            counters["ttc_failures"] = int(counters["ttc_failures"]) + 1
            errors = counters["errors"]
            assert isinstance(errors, list)
            if len(errors) < 5:
                errors.append(f"{type(exc).__name__}: {exc}"[:200])
            raise  # the caller's except sets TTC = 2.0, keep that behaviour observable

    def counting_progress(self):
        original_progress(self)
        counters["progress_scenes"] = int(counters["progress_scenes"]) + 1
        bad = ~np.isfinite(self._progress_raw)
        if bad.any():
            counters["progress_nan_scenes"] = int(counters["progress_nan_scenes"]) + 1
            counters["progress_nan_rows"] = int(counters["progress_nan_rows"]) + int(bad.sum())
            if bad.all():
                counters["progress_all_nan_scenes"] = int(counters["progress_all_nan_scenes"]) + 1

    train_pdm.PDMScorer._calculate_ttc = counting_ttc
    train_pdm.PDMScorer._calculate_progress = counting_progress
    return counters


def expert_progress_under_eval_rules(
    metric_cache, simulator: PDMSimulator, scorer: EvalScorer
) -> float:
    """The quantity eval uses as the progress denominator: expert progress_raw * multiplicative."""
    expert_states = get_trajectory_as_array(
        metric_cache.trajectory, simulator.proposal_sampling, metric_cache.ego_state.time_point
    )
    simulated = simulator.simulate_proposals(
        np.stack([expert_states, expert_states], axis=0), metric_cache.ego_state
    )
    scorer.score_proposals(
        simulated,
        metric_cache.observation,
        metric_cache.centerline,
        metric_cache.route_lane_ids,
        metric_cache.drivable_area_map,
    )
    multiplicative = scorer._multi_metrics.prod(axis=0)
    return float(scorer._progress_raw[0] * multiplicative[0])


def load_cached_pdm_progress(path: Path) -> np.ndarray:
    with lzma.open(path, "rb") as f:
        return np.asarray(pickle.load(f).pdm_progress)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    # Midranks, not argsort positions: proposal scores tie constantly (every colliding
    # candidate scores exactly 0), and breaking those ties by array order would report
    # agreement or disagreement that is pure index coincidence.
    def rank(x: np.ndarray) -> np.ndarray:
        order = np.argsort(x, kind="stable")
        sorted_x = x[order]
        ranks = np.empty(len(x), dtype=np.float64)
        start = 0
        while start < len(x):
            stop = start
            while stop + 1 < len(x) and sorted_x[stop + 1] == sorted_x[start]:
                stop += 1
            ranks[order[start : stop + 1]] = 0.5 * (start + stop)
            start = stop + 1
        return ranks

    ra, rb = rank(a), rank(b)
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def percentiles(values: np.ndarray, label: str, quantiles=(50, 90, 99, 100)) -> None:
    if len(values) == 0:
        print(f"  {label}: no samples")
        return
    text = "  ".join(f"p{q}={np.percentile(values, q):.6f}" for q in quantiles)
    print(f"  {label}: mean={values.mean():.6f}  {text}")


def find_real_proposals(dump_glob: Optional[str]) -> Dict[str, np.ndarray]:
    """Model proposals dumped by run_eval_oracle.sh, if a rank-prediction dir was given."""
    if not dump_glob:
        return {}
    proposals: Dict[str, np.ndarray] = {}
    for path in sorted(Path().glob(dump_glob)):
        with open(path, "rb") as f:
            for token, prediction in pickle.load(f).items():
                if "proposals" in prediction:
                    proposals[token] = np.asarray(prediction["proposals"], dtype=np.float64)
    return proposals


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-tokens", type=int, default=int(os.getenv("NUM_TOKENS", "200")))
    parser.add_argument(
        "--eval-cache",
        default=os.getenv(
            "EVAL_METRIC_CACHE",
            "/mnt/tf-mdriver-jfs/dataset/navsim/mdriver_release/metric_cache",
        ),
    )
    parser.add_argument(
        "--train-cache",
        default=str(Path(os.environ["NAVSIM_METRIC_CACHE_ROOT"]) / "ipad_metric_cache"),
    )
    parser.add_argument(
        "--proposal-dump",
        default=os.getenv("PROPOSAL_DUMP", ""),
        help="glob for rank_*.pkl from run_eval_oracle.sh, to use real model proposals",
    )
    args = parser.parse_args()

    print("=" * 78)
    print("STAGE 1  cache inventory")
    print("=" * 78)
    eval_loader = MetricCacheLoader(Path(args.eval_cache))
    train_loader = MetricCacheLoader(Path(args.train_cache))
    eval_paths = eval_loader.metric_cache_paths
    train_paths = train_loader.metric_cache_paths
    shared = sorted(set(eval_paths) & set(train_paths))
    print(f"  eval  cache {args.eval_cache}\n          {len(eval_paths)} tokens (has .trajectory)")
    print(f"  train cache {args.train_cache}\n          {len(train_paths)} tokens (has .pdm_progress)")
    print(f"  shared tokens: {len(shared)}")

    counters = install_scorer_probes()
    from navsim.agents.chainflow_vla.utils.pdm_score import get_scores

    proposals, proposal_speeds = build_proposal_bank()
    real_proposals = find_real_proposals(args.proposal_dump)
    if real_proposals:
        print(f"  real dumped proposals available for {len(real_proposals)} tokens")

    simulator = PDMSimulator(SAMPLING)
    eval_scorer = EvalScorer(SAMPLING)

    if shared:
        tokens = shared[: args.num_tokens]
        print()
        print("=" * 78)
        print(f"STAGE 2  progress denominator, cached pdm_progress vs eval's expert progress")
        print("=" * 78)
        progress_abs_err: List[float] = []
        shapes = set()
        for token in tokens:
            try:
                cached = load_cached_pdm_progress(train_paths[token])
                shapes.add(np.shape(cached))
                with lzma.open(eval_paths[token], "rb") as f:
                    metric_cache = pickle.load(f)
                reference = expert_progress_under_eval_rules(metric_cache, simulator, eval_scorer)
                progress_abs_err.append(abs(float(np.ravel(cached)[0]) - reference))
            except Exception as exc:  # noqa: BLE001 - a per-token failure must not kill the gate
                print(f"  token {token} failed: {type(exc).__name__}: {exc}")
        print(f"  cached pdm_progress shapes seen: {sorted(shapes)}")
        errors = np.array(progress_abs_err)
        percentiles(errors, "|cached - eval| progress [m]")
        exact = float((errors < 1e-6).mean()) if len(errors) else float("nan")
        print(f"  fraction matching within 1e-6: {exact:.4f}")
        print(
            "  VERDICT: reward aggregation is mathematically identical to eval"
            if exact > 0.999
            else "  VERDICT: DIFFERENT -- the reward's progress denominator is not eval's"
        )

        print()
        print("=" * 78)
        print("STAGE 3  end-to-end score of 64 proposals, train reward vs eval metric")
        print("=" * 78)
        mae: List[float] = []
        rho: List[float] = []
        argmax_hit: List[float] = []
        gap_at_train_argmax: List[float] = []
        for token in tokens:
            candidate = real_proposals.get(token, proposals)
            try:
                with lzma.open(eval_paths[token], "rb") as f:
                    metric_cache = pickle.load(f)
                eval_scores = np.array(
                    [
                        result.score
                        for result in pdm_score_all_proposals(
                            metric_cache=metric_cache,
                            proposals=candidate,
                            future_sampling=simulator.proposal_sampling,
                            simulator=simulator,
                            scorer=eval_scorer,
                        )
                    ]
                )
                train_scores = get_scores(
                    [{"token": train_paths[token], "poses": candidate, "test": True}]
                )[0][0][:, -1]
            except Exception as exc:  # noqa: BLE001
                print(f"  token {token} failed: {type(exc).__name__}: {exc}")
                continue
            mae.append(float(np.abs(train_scores - eval_scores).mean()))
            rho.append(spearman(train_scores, eval_scores))
            argmax_hit.append(float(int(train_scores.argmax()) == int(eval_scores.argmax())))
            gap_at_train_argmax.append(
                float(eval_scores.max() - eval_scores[int(train_scores.argmax())])
            )
        source = "real model proposals where available" if real_proposals else "synthetic arc bank"
        print(f"  proposals: {source}, {len(mae)} tokens x {len(proposals)} candidates")
        percentiles(np.array(mae), "per-token MAE")
        finite_rho = np.array([r for r in rho if np.isfinite(r)])
        percentiles(finite_rho, "Spearman rho", quantiles=(1, 10, 50, 90))
        print(f"  argmax agreement: {np.mean(argmax_hit):.4f}")
        percentiles(
            np.array(gap_at_train_argmax), "eval score lost by trusting the train reward's argmax"
        )
    else:
        print("\nSTAGE 2/3 SKIPPED: the two caches share no tokens, so no scene can be scored")
        print("both ways. Either point --eval-cache at a root covering navtrain, or build an")
        print("eval-flavour cache for a few hundred navtrain tokens.")
        tokens = sorted(train_paths)[: args.num_tokens]
        for token in tokens:
            try:
                get_scores([{"token": train_paths[token], "poses": proposals, "test": True}])
            except Exception as exc:  # noqa: BLE001
                print(f"  token {token} failed: {type(exc).__name__}: {exc}")

    print()
    print("=" * 78)
    print("STAGE 4  training scorer robustness")
    print("=" * 78)
    scenes = int(counters["scenes"])
    failures = int(counters["ttc_failures"])
    print(f"  scenes scored by the training scorer: {scenes}")
    rate = failures / scenes if scenes else float("nan")
    print(f"  TTC exception fired (sets TTC=2.0 for all 64): {failures}  rate={rate:.4f}")
    for message in counters["errors"]:  # type: ignore[union-attr]
        print(f"    {message}")

    # A NaN reward would silently poison the RL gradient, so find out whether the
    # line_locate_point warning comes from the degenerate standstill rows or from real ones.
    out_of_range = 0
    nonfinite_scenes = 0
    nonfinite_by_row = np.zeros(len(proposals), dtype=np.int64)
    checked = 0
    for token in sorted(train_paths)[: min(args.num_tokens, 50)]:
        try:
            scores = get_scores([{"token": train_paths[token], "poses": proposals, "test": True}])[0][0][:, -1]
        except Exception:  # noqa: BLE001
            continue
        checked += 1
        out_of_range += int((scores > 1.0 + 1e-9).any())
        bad = ~np.isfinite(scores)
        if bad.any():
            nonfinite_scenes += 1
            nonfinite_by_row += bad.astype(np.int64)
    print(f"  scenes with a reward above 1.0: {out_of_range} / {checked}")
    print(f"  scenes with a non-finite reward: {nonfinite_scenes} / {checked}")

    progress_scenes = int(counters["progress_scenes"])
    nan_scenes = int(counters["progress_nan_scenes"])
    nan_rows = int(counters["progress_nan_rows"])
    all_nan = int(counters["progress_all_nan_scenes"])
    print()
    print("  centerline.project returning NaN -- silently becomes ego_progress = 1.0:")
    rate = nan_scenes / progress_scenes if progress_scenes else float("nan")
    print(f"    scenes touched: {nan_scenes} / {progress_scenes}  rate={rate:.4f}")
    print(f"    of those, every proposal NaN: {all_nan}")
    print(f"    total proposal rows affected: {nan_rows}")
    if nan_scenes:
        print(
            "    => in those scenes the progress reward is a constant, so ~51% of the"
            " oracle gap has no gradient there"
        )
    if nonfinite_by_row.any():
        offending = np.flatnonzero(nonfinite_by_row)
        speeds = sorted(set(np.round(proposal_speeds[offending], 2)))
        print(f"    affected rows: {len(offending)} / {len(proposals)}, built from speeds {speeds}")
        print(
            "    VERDICT: artefact of the standstill rows in the synthetic bank"
            if max(speeds) < 1e-6
            else "    VERDICT: REAL -- moving trajectories also produce NaN, the reward needs a guard"
        )


if __name__ == "__main__":
    main()
