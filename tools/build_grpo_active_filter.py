#!/usr/bin/env python
# ------------------------------------------------------------------------
# Copyright (c) 2026 AFARI-Model. All Rights Reserved.
# ------------------------------------------------------------------------
"""
Turn one epoch of GRPO reward-std dumps into a `scene_filter` yaml of the scenes that carry gradient.

Why this gate and not "Stage 2 scored badly here": with `drop_degenerate_groups: true` the loss
already zeroes any scene whose K draws all earn the same reward, and divides by the count of the
rest. So `reward_std > 0` is not a heuristic for "hard" -- it is the exact set of scenes the gradient
is built from. A low Stage 2 score is neither necessary nor sufficient for it.

What it costs: the mask is measured at finite K, so it misclassifies scenes whose spread is small but
nonzero. Split-half over K=8 on 300 navtrain scenes put agreement at 0.9267 (phi +0.85), and a mask
built from 4 draws kept 43.7% of scenes for a 2.29x speedup while retaining 84.0% of gradient mass --
16% lost in 4.7% of scenes. The gradient is *not* unchanged. `--agg max` is the default for that
reason: a false negative deletes a scene's gradient for the whole run, a false positive only costs
time.

Usage:
    python tools/build_grpo_active_filter.py exp/var/grpo_std_dump/08.21_run
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
SCENE_FILTER_DIR = REPO_ROOT / "navsim/planning/script/config/common/train_test_split/scene_filter"


def _read_dumps(dump_dir: Path, agg: str) -> Dict[str, float]:
    rank_files = sorted(dump_dir.glob("rank*.csv"))
    if not rank_files:
        raise FileNotFoundError(f"No rank*.csv under {dump_dir}")

    per_token: Dict[str, List[float]] = defaultdict(list)
    malformed = 0
    for rank_file in rank_files:
        with open(rank_file) as f:
            for line in f:
                token, _, value = line.strip().partition(",")
                if not token or not value:
                    malformed += 1
                    continue
                per_token[token].append(float(value))

    print(f"read {len(rank_files)} rank files, {sum(len(v) for v in per_token.values())} rows, "
          f"{len(per_token)} unique tokens" + (f", {malformed} malformed" if malformed else ""))

    reduce = max if agg == "max" else (lambda v: sum(v) / len(v))
    return {token: float(reduce(values)) for token, values in per_token.items()}


def _split_base(base_yaml: Path) -> tuple:
    """Return the base filter's lines above its `tokens:` block, plus the token set it declares."""
    base_lines = base_yaml.read_text().splitlines()
    starts = [i for i, line in enumerate(base_lines) if line.rstrip().rstrip(":") == "tokens"]
    if len(starts) != 1:
        raise ValueError(f"{base_yaml} has {len(starts)} `tokens:` blocks, expected exactly 1")

    preamble = base_lines[:starts[0]]
    tokens = {line.strip().lstrip("- ").strip("'\"") for line in base_lines[starts[0] + 1:] if line.strip()}
    return preamble, tokens


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dump_dir", type=Path, help="directory VAR_GRPO_STD_DUMP pointed at")
    parser.add_argument("--threshold", type=float, default=1e-6,
                        help="keep a scene when its reward std exceeds this; matches the loss's active mask")
    parser.add_argument("--agg", choices=("max", "mean"), default="max",
                        help="how to combine repeated sightings of a token across epochs")
    parser.add_argument("--base-filter", type=Path, default=SCENE_FILTER_DIR / "navtrain.yaml",
                        help="scene_filter to inherit log_names and frame_interval from")
    parser.add_argument("--out", type=Path, default=SCENE_FILTER_DIR / "navtrain_grpo_active.yaml")
    args = parser.parse_args()

    stds = _read_dumps(args.dump_dir, args.agg)
    preamble, base_tokens = _split_base(args.base_filter)

    absent = [token for token in stds if token not in base_tokens]
    if absent:
        # Non-fatal: a dump taken at a different frame_interval will not fully overlap. A large
        # count means the base filter is the wrong one.
        print(f"WARNING: {len(absent)}/{len(stds)} dumped tokens are absent from {args.base_filter.name}")
    stds = {token: std for token, std in stds.items() if token in base_tokens}
    kept = sorted(token for token, std in stds.items() if std > args.threshold)

    total_mass = sum(stds.values())
    kept_mass = sum(stds[token] for token in kept)
    keep_frac = len(kept) / len(stds)
    # Mass is the proxy for gradient magnitude: at `advantage_normalize=none` a scene's contribution
    # is sum_k |r_k - mean|, which scales with its std, so the ratio below is what dropping costs.
    mass_frac = kept_mass / total_mass if total_mass > 0 else 0.0

    header = [
        f"Generated by tools/build_grpo_active_filter.py from {args.dump_dir}",
        f"base={args.base_filter.name} agg={args.agg} threshold={args.threshold:g}",
        f"kept {len(kept)}/{len(stds)} scenes ({keep_frac:.2%}), speedup {1.0 / keep_frac:.2f}x, "
        f"gradient mass retained {mass_frac:.2%}",
        f"unseen by the dump: {len(base_tokens) - len(stds)} of {args.base_filter.name}'s "
        f"{len(base_tokens)} tokens, dropped as well",
        "Scenes are those whose GRPO group had nonzero reward std, i.e. the ones the loss's",
        "`drop_degenerate_groups` mask already kept. Measured at finite K, so it is not exact.",
    ]
    for line in header:
        print(line)

    lines = ["# " + line for line in header] + preamble + ["tokens:"]
    lines.extend(f"  - '{token}'" for token in kept)
    args.out.write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
