#!/usr/bin/env python
"""
Turn a noise-group diagnostic into a SceneFilter yaml holding only the scenes GRPO can learn from.

The gate is the loss's own `active` mask, not an absolute score: loss.py computes
`active = (reward_std > 1e-6)` over the K deployed draws and, with `drop_degenerate_groups: true`,
divides by `active.sum()`. A scene whose K draws all score the same contributes exactly zero
gradient however low its score is, so absolute-score filtering keeps dead scenes and discards live
ones. This selects on the same quantity the loss does.

It is NOT free. `active` has per-sample randomness at eta=1, so a mask fitted on one set of draws
does not fully transfer: measured out-of-sample on the 300-scene K=8 pickle, keeping the top 40% by
std retains 0.826 of the gradient mass and keeping 50% retains 0.840 -- the curve saturates at 0.84,
never 1.0. Buy wall-clock with it, and re-run the baseline: a filtered arm is a different run, not
the same run faster (fewer steps, denser batches, a different LR schedule length).

  python tools/build_active_scene_filter.py PICKLE [PICKLE ...] --out NAME [--mode binary|topfrac]

  --mode binary    keep std > --eps. On the K=8 pickle: 43.7% of scenes, 2.29x, 0.840 mass.
  --mode topfrac   keep the top --frac by std. 0.40 is the efficiency knee (2.5x, 0.826 mass);
                   0.40 -> 0.70 is flat, so anything above 0.40 pays speed for nothing.

Writes navsim/planning/script/config/common/train_test_split/scene_filter/<NAME>.yaml: a copy of
the source filter (--base, default navtrain) with `tokens:` added. Use it as
`train_test_split/scene_filter=<NAME>`.

Note what the measurement has to match. Stage 3 trains at `ddim_sampling_eta: 1.0`; a diagnostic run
through `chainflow_vla_stage2` has no eta key and defaults to 0.0, which is a different sampling
distribution and a different `active` set. Force the eta on the diagnostic, and measure the same
checkpoint Stage 3 will start from -- the mask is a property of the policy, so a new init voids it.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Dict, List

import numpy as np

REPO = Path(__file__).resolve().parents[1]
FILTER_DIR = REPO / "navsim/planning/script/config/common/train_test_split/scene_filter"


def deployed_std(entry: Dict[str, np.ndarray]) -> float:
    """std over the K draws of the score of the trajectory each draw would actually deploy."""
    scores = np.asarray(entry["group_true_scores"], dtype=np.float64)  # [K, num_modes]
    idcs = np.asarray(entry["group_deployed_idcs"], dtype=np.int64)  # [K]
    return float(scores[np.arange(scores.shape[0]), idcs].std())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pickles", nargs="+", type=Path, help="*_proposal_scores.pkl from run_diag_noise_group.sh")
    parser.add_argument("--out", required=True, help="scene_filter name to write, without .yaml")
    parser.add_argument("--mode", choices=("binary", "topfrac"), default="topfrac")
    parser.add_argument("--frac", type=float, default=0.40, help="--mode topfrac: fraction of scenes to keep")
    parser.add_argument("--eps", type=float, default=1e-6, help="--mode binary: std threshold")
    parser.add_argument("--base", default="navtrain", help="scene_filter to copy log_names etc. from")
    parser.add_argument("--dry-run", action="store_true", help="print the statistics, write nothing")
    args = parser.parse_args()

    stds: Dict[str, float] = {}
    for path in args.pickles:
        with open(path, "rb") as handle:
            data = pickle.load(handle)
        for token, entry in data.items():
            if "group_true_scores" not in entry or "group_deployed_idcs" not in entry:
                raise SystemExit(
                    f"{path} has no noise-group columns for {token}: it was produced without "
                    "diffusion_noise_group_diagnostic >= 2, so there is no within-group std to gate on."
                )
            stds[token] = deployed_std(entry)

    tokens_all = np.array(sorted(stds))
    values = np.array([stds[token] for token in tokens_all])
    order = np.argsort(-values)

    if args.mode == "binary":
        keep_mask = values > args.eps
    else:
        num_keep = max(1, int(round(args.frac * len(values))))
        keep_mask = np.zeros(len(values), dtype=bool)
        keep_mask[order[:num_keep]] = True
        # A zero-std scene contributes no gradient, so never keep one just to fill the quota.
        keep_mask &= values > args.eps

    kept: List[str] = tokens_all[keep_mask].tolist()
    mass_total = float(values.sum())
    mass_kept = float(values[keep_mask].sum())

    print(f"scenes measured   : {len(tokens_all)}")
    print(f"std > {args.eps:g}       : {int((values > args.eps).sum())} ({(values > args.eps).mean():.4f})")
    print(f"kept ({args.mode})    : {len(kept)} ({len(kept)/len(tokens_all):.4f})  speedup {len(tokens_all)/max(len(kept),1):.2f}x")
    print(f"in-sample std mass: {mass_kept/max(mass_total,1e-12):.4f}   (out-of-sample retention is lower, ~0.83)")

    if args.dry_run:
        return

    base_path = FILTER_DIR / f"{args.base}.yaml"
    if not base_path.is_file():
        raise SystemExit(f"base scene_filter not found: {base_path}")
    lines = base_path.read_text().splitlines()
    # Drop any `tokens:` block the base already carries; everything else is copied verbatim so the
    # filtered split differs from the base in exactly one field.
    out_lines: List[str] = []
    skipping = False
    for line in lines:
        if skipping and (line.startswith("  - ") or not line.strip()):
            continue
        skipping = line.startswith("tokens:")
        if not skipping:
            out_lines.append(line)
    while out_lines and not out_lines[-1].strip():
        out_lines.pop()

    header = [
        f"# Generated by tools/build_active_scene_filter.py from {len(args.pickles)} diagnostic pickle(s).",
        f"# {args.base} restricted to the {len(kept)} of {len(tokens_all)} measured scenes whose K deployed",
        f"# draws disagree (mode={args.mode}, frac={args.frac}, eps={args.eps:g}) -- i.e. the scenes GRPO's",
        "# `active` mask keeps. Every other scene contributes exactly zero gradient to rl_weight.",
        "# The mask is a property of the checkpoint it was measured on; re-measure after changing the init.",
    ]
    out_lines = header + out_lines + ["tokens:"] + [f"  - '{token}'" for token in kept] + [""]

    out_path = FILTER_DIR / f"{args.out}.yaml"
    out_path.write_text("\n".join(out_lines))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
