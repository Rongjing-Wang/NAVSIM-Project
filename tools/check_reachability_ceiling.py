#!/usr/bin/env python
"""
Step 0a kill switch: how much is a perfect collision/TTC detector worth to the selector?

Reads a `*_proposal_scores.pkl` produced by `tools/run_eval_oracle.sh` (oracle_diagnostic=true):

    {token: {true_scores [64], proposal_logits [64], true_subscores [64, 6]}}

and asks: if the selector knew *exactly* which proposals incur an at-fault collision or a TTC
violation, but kept its current preferences otherwise, what would it score? That number is the
ceiling on any work that replaces the learned NOC/TTC heads with geometry.

    python tools/check_reachability_ceiling.py <proposal_scores.pkl>

Note on what this can and cannot measure: the per-metric *learned* logits are not dumped -- only
the composed scalar `proposal_logits` -- so the six learned subscores cannot be separated and
`ScoreDecoder._compute_pdm_score` cannot be re-evaluated with two columns swapped out. What is
computable is the veto form below. Since NOC and TTC enter the PDM score multiplicatively and are
near-binary (NOC in {0, 0.5, 1}, TTC in {0, 1}), a perfect detector acts almost entirely as a veto,
so the veto ceiling is a tight lower bound on the substitution ceiling.
"""

import pickle
import sys
from pathlib import Path
from typing import Optional

import numpy as np

# Column order of `true_subscores`, fixed by `_sub_scores` in
# navsim/planning/script/run_pdm_score_multi_gpu.py
NOC, DAC, EP, TTC, COMFORT, DDC = range(6)


def _selected(logits: np.ndarray, mask: Optional[np.ndarray] = None) -> int:
    """Argmax of the learned logits, optionally restricted to `mask`. Falls back to
    unrestricted argmax when the mask admits nothing -- a perfect detector that vetoes
    every candidate still has to return a trajectory."""
    if mask is None or not mask.any():
        return int(np.argmax(logits))
    return int(np.flatnonzero(mask)[np.argmax(logits[mask])])


def main(pkl_path: Path) -> int:
    with open(pkl_path, "rb") as f:
        details = pickle.load(f)

    tokens = [t for t, d in details.items() if "true_scores" in d and "proposal_logits" in d]
    if not tokens:
        print(f"no oracle rows in {pkl_path}")
        return 1

    rows = []
    for token in tokens:
        d = details[token]
        true = np.asarray(d["true_scores"], dtype=np.float64)
        logits = np.asarray(d["proposal_logits"], dtype=np.float64)
        sub = np.asarray(d["true_subscores"], dtype=np.float64)

        clean_noc = sub[:, NOC] >= 1.0
        clean_ttc = sub[:, TTC] >= 1.0

        base_idx = _selected(logits)
        rows.append(
            {
                "base": true[base_idx],
                "oracle": true.max(),
                "veto_noc": true[_selected(logits, clean_noc)],
                "veto_ttc": true[_selected(logits, clean_ttc)],
                "veto_both": true[_selected(logits, clean_noc & clean_ttc)],
                # Bounds the whole exercise: perfect geometry can only help on scenes where the
                # currently selected proposal actually fails a geometry term.
                "base_noc_fail": float(not clean_noc[base_idx]),
                "base_ttc_fail": float(not clean_ttc[base_idx]),
                "base_noc": sub[base_idx, NOC],
                "base_ttc": sub[base_idx, TTC],
                # A veto is only useful if some clean proposal exists to fall back to.
                "has_clean": float((clean_noc & clean_ttc).any()),
                "clean_frac": float((clean_noc & clean_ttc).mean()),
            }
        )

    n = len(rows)
    mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}

    print(f"tokens                     : {n}")
    print(f"selected (baseline)        : {mean['base']:.4f}")
    print(f"  + perfect NOC veto       : {mean['veto_noc']:.4f}   ({mean['veto_noc'] - mean['base']:+.4f})")
    print(f"  + perfect TTC veto       : {mean['veto_ttc']:.4f}   ({mean['veto_ttc'] - mean['base']:+.4f})")
    print(f"  + perfect NOC+TTC veto   : {mean['veto_both']:.4f}   ({mean['veto_both'] - mean['base']:+.4f})   <-- ceiling")
    print(f"oracle (perfect selector)  : {mean['oracle']:.4f}   ({mean['oracle'] - mean['base']:+.4f})")
    print()
    print(f"selected proposal fails NOC: {mean['base_noc_fail'] * 100:.2f}% of scenes  (mean NOC {mean['base_noc']:.4f})")
    print(f"selected proposal fails TTC: {mean['base_ttc_fail'] * 100:.2f}% of scenes  (mean TTC {mean['base_ttc']:.4f})")
    print(f"scenes with a clean proposal: {mean['has_clean'] * 100:.2f}%  (mean clean fraction of the 64: {mean['clean_frac'] * 100:.1f}%)")
    print()

    ceiling = mean["veto_both"]
    headroom = ceiling - mean["base"]
    verdict = "PROCEED" if ceiling >= 0.96 else "STOP"
    print(f"verdict: {verdict}  (ceiling {ceiling:.4f}, headroom {headroom:+.4f}; gate is 0.96)")
    if verdict == "STOP":
        print("  perfect geometry is not worth the complexity of the world-model stage.")
    print()
    print("Not answerable from this pickle: the CollisionType breakdown of the at-fault collisions.")
    print("PDMScorer classifies each collision at pdm_scorer.py:324 but keeps no per-proposal record,")
    print("so bucketing by ACTIVE_LATERAL requires instrumenting the scorer and re-running the eval.")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        raise SystemExit(2)
    raise SystemExit(main(Path(sys.argv[1])))
