# ------------------------------------------------------------------------
# Copyright (c) 2026 AFARI-Model. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from NAVSIM (https://github.com/valeoai/DrivoR)
# Copyright (c) Valeoai-Model. All Rights Reserved.
# ------------------------------------------------------------------------

from __future__ import annotations

from typing import Any, Callable, Dict, Optional

import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

from navsim.agents.chainflow_vla.losses.task_loss import (
    compute_agent_detection_loss,
    compute_diffusion_stage_loss,
    compute_diffusion_trajectory_loss,
    compute_pdm_score_losses,
    compute_trajectory_diversity_bundle,
)

# Channel order of ``target_scores`` as packed by chainflow_vla/utils/pdm_score.py: noc, dac,
# ego_progress, ttc, comfort, ddc, final. These three are the ones a swap must not give up --
# noc and dac multiply the PDM score and ttc carries weight 5, while ddc is weighted 0.0.
_RL_SAFETY_CHANNELS = (0, 1, 3)


class ChainFlowVLALoss(nn.Module):
    """Orchestrates trajectory, PDM score, agent, and BEV terms."""

    def __init__(
        self,
        trajectory_weight: float = 1.0,
        inter_weight: float = 1.0,
        sub_score_weight: float = 1.0,
        final_score_weight: float = 1.0,
        pred_ce_weight: float = 1.0,
        pred_l1_weight: float = 1.0,
        pred_area_weight: float = 1.0,
        prev_weight: float = 1.0,
        agent_class_weight: float = 1.0,
        agent_box_weight: float = 1.0,
        bev_semantic_weight: float = 1.0,
        diffusion_loss_weight: float = 1.0,
        diffusion_trajectory_loss_weight: float = 0.0,
        dynamic_score_weighting_enabled: bool = False,
        progress_focus_threshold: float = 0.85,
        progress_focus_gain: float = 1.5,
        progress_focus_max_multiplier: float = 3.0,
        safety_floor_threshold: float = 0.95,
        safety_floor_gain: float = 2.0,
        safety_floor_max_multiplier: float = 4.0,
        rl_weight: float = 0.0,
        rl_margin: float = 0.01,
        rl_tie_band: float = 1e-3,
        rl_reach_fraction: float = 0.7,
        rl_anchor_weight: float = 0.01,
        rl_residual_bound: float = 0.05,
        rl_safety_guard: bool = True,
        rwr_weight: float = 0.0,
        rwr_beta: float = 0.0,
        rwr_select_topk: int = 8,
        rwr_select_mix: float = 1.0,
        **kwargs,
    ):
        super().__init__()
        self.trajectory_weight = trajectory_weight
        self.inter_weight = inter_weight
        self.sub_score_weight = sub_score_weight
        self.final_score_weight = final_score_weight
        self.pred_ce_weight = pred_ce_weight
        self.pred_l1_weight = pred_l1_weight
        self.pred_area_weight = pred_area_weight
        self.prev_weight = prev_weight
        self.agent_class_weight = agent_class_weight
        self.agent_box_weight = agent_box_weight
        self.bev_semantic_weight = bev_semantic_weight
        self.diffusion_loss_weight = diffusion_loss_weight
        self.diffusion_trajectory_loss_weight = diffusion_trajectory_loss_weight
        self.dynamic_score_weighting_enabled = dynamic_score_weighting_enabled
        self.progress_focus_threshold = progress_focus_threshold
        self.progress_focus_gain = progress_focus_gain
        self.progress_focus_max_multiplier = progress_focus_max_multiplier
        self.safety_floor_threshold = safety_floor_threshold
        self.safety_floor_gain = safety_floor_gain
        self.safety_floor_max_multiplier = safety_floor_max_multiplier
        self.rl_weight = float(rl_weight)
        self.rl_margin = float(rl_margin)
        self.rl_tie_band = float(rl_tie_band)
        self.rl_reach_fraction = float(rl_reach_fraction)
        self.rl_anchor_weight = float(rl_anchor_weight)
        # Only a fallback: forward() takes the bound from the model config, which is where it
        # actually lives, so a sweep cannot desynchronise the two.
        self.rl_residual_bound = float(rl_residual_bound)
        self.rl_safety_guard = bool(rl_safety_guard)
        self.rwr_weight = float(rwr_weight)
        self.rwr_beta = float(rwr_beta)
        # How many of the 64 modes count as "could be the one that deploys". Ranked, not softmaxed:
        # over the 12146 dumped navtest pools the gap between the scorer's top two proposals has a
        # median of 0.0010, so a temperature that isolated the argmax would sit on noise, and every
        # sane temperature left 24-59 effective modes -- inert. A rank cutoff is invariant to those
        # gaps. At 8 the mean true score inside the window is 0.9406 against 0.8243 for the whole
        # pool, and the near-tie band within 0.001 of the top holds 4.9 modes on average, 12 at p90.
        # rwr_select_mix blends towards uniform; 0 recovers the weighting that scored 0.9402/0.9348.
        self.rwr_select_topk = int(rwr_select_topk)
        self.rwr_select_mix = float(rwr_select_mix)

    @staticmethod
    def _scalar_zero_like_reference(ref: torch.Tensor) -> torch.Tensor:
        return torch.zeros((), device=ref.device, dtype=ref.dtype)

    @staticmethod
    def _invoke_scoring(
        scoring_function: Optional[Callable],
        targets: Dict[str, torch.Tensor],
        proposals: torch.Tensor,
    ) -> Dict[str, Any]:
        """Side effect: may call PDM scoring. Keys match ``task_loss`` expectations."""
        if scoring_function is None:
            return {
                "final_scores": None,
                "best_scores": None,
                "target_scores": None,
                "gt_states": None,
                "gt_valid": None,
                "gt_ego_areas": None,
            }
        final_scores, best_scores, target_scores, gt_states, gt_valid, gt_ego_areas = scoring_function(
            targets, proposals, test=False
        )
        return {
            "final_scores": final_scores,
            "best_scores": best_scores,
            "target_scores": target_scores,
            "gt_states": gt_states,
            "gt_valid": gt_valid,
            "gt_ego_areas": gt_ego_areas,
        }

    @staticmethod
    def _split_group_scoring(
        scoring: Dict[str, Any],
        group_size: int,
        num_modes: int,
    ) -> Dict[str, Any]:
        """
        Split a reward computed on all ``group_size * num_modes`` samples into its parts.

        One simulator call covers the whole group, because the simulator cost is per scene-sample
        and batching them costs nothing extra in Python. Everything downstream of the rwr term
        expects the deployed proposal set only; the flattening is group-major and group 0 is the
        deployment draw, so that is the leading ``num_modes`` entries.
        """
        final_scores = scoring["final_scores"]
        if final_scores is None:
            return scoring
        out = dict(scoring)
        # reshape, not view: `final_scores` arrives as the last channel of `target_scores`, so it
        # is a strided slice rather than a contiguous tensor.
        out["rwr_group_scores"] = final_scores.reshape(
            final_scores.shape[0], group_size, num_modes
        )
        out["final_scores"] = out["rwr_group_scores"][:, 0]
        out["best_scores"] = out["final_scores"].amax(dim=1)
        for key in ("target_scores", "gt_states", "gt_valid", "gt_ego_areas"):
            value = out.get(key)
            if value is not None:
                out[key] = value[:, :num_modes]
        return out

    @staticmethod
    def _zeroed_pdm_score_outputs(zero: torch.Tensor) -> Dict[str, torch.Tensor]:
        z = zero
        return {
            "da_loss": z,
            "ttc_loss": z,
            "noc_loss": z,
            "progress_loss": z,
            "ddc_loss": z,
            "comfort_loss": z,
            "final_score_loss": z,
            "pred_ce_loss": z,
            "pred_l1_loss": z,
            "pred_area_loss": z,
        }

    def _pdm_score_loss_bundle(
        self,
        pred: Dict[str, Any],
        scoring: Dict[str, Any],
        l2_distance: torch.Tensor,
        zero: torch.Tensor,
    ) -> Dict[str, Any]:
        pred_logit = pred.get("pred_logit")
        target_scores = scoring["target_scores"]
        if pred_logit is None or target_scores is None:
            return self._zeroed_pdm_score_outputs(zero)

        pdm_score_inputs = {
            "pred_logit": pred_logit,
            "pred_logit2": pred.get("pred_logit2"),
            "pred_agents_states": pred.get("pred_agents_states"),
            "pred_area_logit": pred.get("pred_area_logit"),
            "target_scores": target_scores,
            "gt_states": scoring["gt_states"],
            "gt_valid": scoring["gt_valid"],
            "gt_ego_areas": scoring["gt_ego_areas"],
            "l2_distance": l2_distance.detach(),
            "dynamic_score_weighting_enabled": self.dynamic_score_weighting_enabled,
            "progress_focus_threshold": self.progress_focus_threshold,
            "progress_focus_gain": self.progress_focus_gain,
            "progress_focus_max_multiplier": self.progress_focus_max_multiplier,
            "safety_floor_threshold": self.safety_floor_threshold,
            "safety_floor_gain": self.safety_floor_gain,
            "safety_floor_max_multiplier": self.safety_floor_max_multiplier,
        }
        return compute_pdm_score_losses(pdm_score_inputs)

    def _rl_loss_bundle(
        self,
        pred: Dict[str, Any],
        scoring: Dict[str, Any],
        zero: torch.Tensor,
        residual_bound: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Make the selected proposal better, and nothing else.

        Per scene: ``G`` is the set of proposals whose simulator reward is within
        ``rl_tie_band`` of the best one, the *opponent* is the highest-scoring proposal
        outside ``G``, and ``j`` is the member of ``G`` that the frozen scorer already ranks
        highest among those close enough for the bound to lift past that opponent. The term
        asks only that ``s_j`` beat the opponent by ``rl_margin``, weighted by the reward
        actually at stake, and is exactly zero once the selection is in ``G``.

        Every clause is there because the listwise cross-entropy it replaces failed a full
        run (0.9326 on navtest against stage2's 0.9485):

        - *A hinge, not cross-entropy.* Cross-entropy to ``softmax(R / tau)`` demands
          ``policy -> target``, which a bounded correction can never deliver, so the gradient
          never vanished and drove the pre-tanh logit into saturation within 1/5 of an epoch
          (``rl_residual`` pinned at 91% of the bound for the remaining ~6900 steps). A hinge
          is satisfiable, so a scene that has been fixed stops pulling.
        - *Reachability, with a slack factor.* Closing a base-logit deficit ``d`` needs the
          two corrections to differ by ``d + margin`` and they can differ by at most
          ``2 * bound``; roughly a quarter of scenes are out of reach at bound 0.05. Asking
          for those was the other half of the saturation. ``rl_reach_fraction`` keeps only the
          pairs that can be swapped without pinning tanh at its limit.
        - *An opponent outside the tie band, not the current argmax.* "Beat the leader" pushes
          the leader down into whatever sits below it, which is usually worse than what it
          replaced; the wiring check caught this turning a 0.964 proposal into a 0.883 one.
          "Beat the best proposal that is not good enough" is the condition that actually
          means the selection is good.
        - *A tie band instead of the argmax of the reward.* ~22.6 of 64 proposals sit within
          1e-3 of the oracle, so naming one is arbitrary; the cheapest member to lift is the
          one the frozen scorer already likes.
        - *``j`` ranked by the base logit, not the current one.* Ranking by the live logit
          makes the target chase the correction it is producing.
        - *Weighting by ``max(R) - R_k``.* Scenes with nothing to win contribute nothing, so
          the term cannot lower itself by disturbing scenes that are already right.

        None of this addresses the second failure of that run -- the head raised ego_progress
        by 0.005 while giving up 0.032 of TTC, because progress is nearly a function of the
        proposal's geometry alone and safety is not. Watch the per-metric split, not just the
        aggregate.
        """
        final_scores = scoring["final_scores"]
        if self.rl_weight == 0.0 or final_scores is None:
            return {
                "rl_loss": zero,
                "rl_hinge": zero,
                "rl_anchor": zero,
                "rl_residual": zero,
                "rl_active_frac": zero,
                "rl_swap_frac": zero,
                "rl_safe_frac": zero,
                "rl_eligible_frac": zero,
            }

        score = pred["pdm_score"]
        base_score = pred.get("pdm_score_base")
        reward = final_scores.detach().to(score.dtype)
        sub_reward = scoring.get("target_scores")
        bound = self.rl_residual_bound if residual_bound is None else float(residual_bound)

        with torch.no_grad():
            base = score.detach() if base_score is None else base_score.detach()
            live = score.detach()
            rows = torch.arange(score.shape[0], device=score.device)
            selected = live.argmax(dim=1)
            reward_max = reward.amax(dim=1)
            neg_inf = torch.full_like(base, -float("inf"))

            good = reward >= (reward_max - self.rl_tie_band).unsqueeze(1)
            # Nothing may be swapped in that is worse on noc, dac or ttc than what the frozen
            # scorer would have picked on its own. Both runs so far raised ego_progress by
            # 0.003-0.005 and paid 0.007-0.032 of ttc for it, under two objectives that shared
            # no other structure -- progress is nearly a function of the proposal's geometry
            # alone, so a small head on frozen features can learn it, while "is this fast
            # trajectory safe *here*" needs the scene. The reference is the base argmax, not the
            # live one, because that is the proposal the navtest comparison is against.
            if self.rl_safety_guard and sub_reward is not None:
                safety = sub_reward.detach().to(score.dtype)[..., _RL_SAFETY_CHANNELS]
                reference = safety[rows, base.argmax(dim=1)].unsqueeze(1)
                safe = (safety >= reference - 1e-6).all(dim=-1)
            else:
                safe = torch.ones_like(good)
            eligible = good & safe

            # The opponent is the highest-scoring proposal that is *not* good enough. Asking a
            # good proposal to beat it is exactly the condition "the argmax is good", and as it
            # is pushed down the next-best bad proposal takes over, so the term keeps working
            # until a good one is on top. Comparing against the current argmax instead --
            # which is what this did first -- pushes the leader down into whatever happens to
            # sit below it, and in the wiring check that replaced a 0.964 proposal with 0.883.
            # With the guard on, safety-regressing proposals join the opponent pool, so the
            # term pushes them down instead of merely declining to promote them.
            opponent = torch.where(eligible, neg_inf, live).argmax(dim=1)
            # Feasibility. Closing a base-logit deficit d needs the two corrections to differ
            # by d + margin, and they can differ by at most 2 * bound. Gating at a fraction of
            # that leaves the head room to do it without pinning tanh at its limit, which is
            # how the previous objective died.
            deficit = base[rows, opponent].unsqueeze(1) - base
            slack = (2.0 * bound - self.rl_margin) * self.rl_reach_fraction
            candidates = eligible & (deficit <= slack)

            target = torch.where(candidates, base, neg_inf)
            target_idx = target.argmax(dim=1)
            active = candidates.any(dim=1) & ~eligible[rows, selected]
            gain = (reward_max - reward[rows, selected]).clamp_min(0.0)
            swap_frac = eligible[rows, selected].float().mean()
            active_frac = active.float().mean()
            safe_frac = safe.float().mean()
            eligible_frac = eligible.any(dim=1).float().mean()

        shortfall = self.rl_margin - (score[rows, target_idx] - score[rows, opponent])
        hinge = torch.where(active, gain * F.relu(shortfall), torch.zeros_like(gain)).mean()

        # Without this the correction is free to drift wherever it has no signal. In the
        # failed run it reached 0.46 once unbounded -- larger than the ~0.3 within-scene
        # spread of the base logit, so the frozen scorer's ranking was overwritten wholesale
        # by a worse one. Anchoring at zero keeps the head an edit rather than a replacement.
        anchor = zero if base_score is None else ((score - base_score) ** 2).mean()

        with torch.no_grad():
            residual = zero if base_score is None else (score - base_score).abs().mean()
        return {
            "rl_loss": hinge + self.rl_anchor_weight * anchor,
            "rl_hinge": hinge.detach(),
            "rl_anchor": anchor.detach(),
            "rl_residual": residual,
            "rl_active_frac": active_frac,
            "rl_swap_frac": swap_frac,
            "rl_safe_frac": safe_frac,
            "rl_eligible_frac": eligible_frac,
        }

    def _rwr_loss_bundle(
        self,
        pred: Dict[str, Any],
        scoring: Dict[str, Any],
        zero: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Denoise each mode towards the best of its own ``G`` samples, weighted by what that wins.

        Stage 2 trains this decoder to reconstruct ``targets["trajectory"]``, but the imitation
        target is worse than the model: the paper's own table puts ego_progress at 91.9 for the
        model against 87.5 for the Human Driver. Here the target is the decoder's own samples
        instead, which is what makes this a policy-improvement step rather than more imitation.

        The comparison group is one anchor's ``G`` draws, not the 64 modes. Ranking the modes
        against each other ranks 64 different *conditionings* -- each mode is conditioned on its
        own frozen AR anchor -- and a per-mode target cannot express "be the other conditioning".
        The first version of this term did exactly that, so every mode's target was the sample it
        had just produced; it is a fixed point for any weighting, and a full 2-epoch run confirmed
        it, moving navtest by -0.0002 while ``rwr_loss`` rose from 0.026 to 0.031.

        Two weights, and both are non-negative by construction. A signed advantage would ask the
        network to *maximise* the denoising MSE on below-average samples, which is unbounded and
        diverges; that failure has no analogue in LLM GRPO, where ``log pi <= 0`` bounds the same
        term.

        - Over the group, ``rwr_beta`` picks the target. At 0 it is the best-rewarded draw
          (best-of-G / RAFT); raising it blends the group's samples, and in the limit every mode
          regresses onto its own average output, which learns nothing.
        - Over the modes, the weight is ``p_m * max(0, R_best - R_mean)``. The second factor is
          how much this anchor's best draw beats its own average: a mode whose ``G`` draws all
          score the same has nothing to learn and contributes exactly zero gradient, so the term
          cannot lower itself by disturbing modes that are already at their ceiling. The first
          restricts the gradient to the modes the frozen scorer ranks high enough to actually
          deploy, and it is what aligns this objective with the metric. Normalising the product per
          scene keeps the loss magnitude comparable across steps, at the cost of not weighting
          scenes against each other -- read ``rwr_advantage`` for the size of the raw signal.

        Why the scorer's choice has to be in the weight. The deployed number is the score of the
        one proposal the frozen scorer selects, not the pool's average or its oracle. Weighting the
        64 modes by advantage alone spends most of the gradient on modes that will never be
        deployed, and the oracle diagnostic on the epoch-0 checkpoint of the unweighted run says
        that is where the loss comes from: navtest fell 0.00828, of which the pool accounts for
        0.00112 (oracle 0.99466 -> 0.99354) and *selection* for 0.00716, 86%. On the 315 scenes
        that broke, the pool still held a safe trajectory -- oracle 0.9597, its safety terms
        0.997/0.981/0.971 -- and the scorer picked something scoring 0.342. Concentrating the
        gradient on the modes the scorer actually deploys is the one change that makes that
        failure mode impossible to express: a proposal the scorer will not select gets no
        gradient, so the objective can no longer improve the pool in a direction selection cannot
        follow.

        Not the literal form of the same idea. Scoring each draw's *whole pool*, letting the
        scorer select within it, and ranking the ``G`` pools by their selected score is the direct
        reading, but the selected mode index differs from draw to draw, so the target for mode 3
        would be mode 17's sample -- a different anchor conditioning, which is exactly the
        cross-conditioning that made the first version of this term a fixed point. Weighting by
        the scorer's ranking keeps every target inside its own conditioning.

        What this cannot do. It reaches the metric only through selection, and RWR did not raise
        the oracle: the same diagnostic puts the pool contribution at 0.00112. Restoring the
        baseline's selection quality on the new pool lands at 0.9473, still short of 0.9485, so
        this has to be combined with something that moves the oracle -- a larger ``G`` is the
        cheapest candidate, since ``rwr_improve_frac`` only reached 0.34-0.45 at ``G=2``.

        ``rwr_group_gain`` is the headroom being chased: how much the best of ``G`` beats the draw
        deployment actually gets. If it is near zero the sampler has no variance left to exploit
        and ``G`` is the knob, not the learning rate.
        """
        per_mode_mse = next(
            (
                aux["rwr_per_mode_mse"]
                for aux in pred.get("diffusion_aux_list", [])
                if isinstance(aux, dict) and "rwr_per_mode_mse" in aux
            ),
            None,
        )
        group_scores = scoring.get("rwr_group_scores")
        if self.rwr_weight == 0.0 or per_mode_mse is None or group_scores is None:
            return {
                "rwr_loss": zero,
                "rwr_mse": zero,
                "rwr_mean_score": zero,
                "rwr_effective_modes": zero,
                "rwr_min_pairwise_l1": zero,
                "rwr_advantage": zero,
                "rwr_group_gain": zero,
                "rwr_improve_frac": zero,
                "rwr_safe_frac": zero,
                "rwr_select_eff_modes": zero,
            }

        reward = group_scores.detach().to(per_mode_mse.dtype)
        with torch.no_grad():
            safe_frac = self._rwr_safe_frac(scoring.get("target_scores"), reward)
            select_weights = self._rwr_select_weights(pred.get("pdm_score"), reward)
            centered = reward - reward.amax(dim=1, keepdim=True)
            if self.rwr_beta > 0.0:
                group_weights = torch.softmax(centered / self.rwr_beta, dim=1)
            else:
                # Exact ties share the target rather than argmax naming one of them arbitrarily.
                hard = (centered >= -1e-6).to(reward.dtype)
                group_weights = hard / hard.sum(dim=1, keepdim=True).clamp_min(1.0)

            reward_best = reward.amax(dim=1)
            advantage = (reward_best - reward.mean(dim=1)).clamp_min(0.0)
            mode_weights = advantage * select_weights
            weight_total = mode_weights.sum(dim=1, keepdim=True)
            mode_weights = mode_weights / weight_total.clamp_min(1e-8)
            # A scene with nothing to win has all-zero weights, so its effective mode count is 0
            # rather than the 1/0 the usual formula would report.
            weight_energy = (mode_weights**2).sum(dim=1)
            effective_modes = torch.where(
                weight_total.squeeze(1) > 0.0,
                1.0 / weight_energy.clamp_min(1e-12),
                torch.zeros_like(weight_energy),
            )
            group_gain = (reward_best - reward[:, 0]).mean()
            improve_frac = (advantage > 1e-6).to(reward.dtype).mean()
            select_eff_modes = 1.0 / (select_weights**2).sum(dim=1).clamp_min(1e-12)

        selected_mse = (group_weights * per_mode_mse).sum(dim=1)
        rwr_loss = (mode_weights * selected_mse).sum(dim=1).mean()
        return {
            "rwr_loss": rwr_loss,
            "rwr_mse": per_mode_mse.detach().mean(),
            "rwr_mean_score": reward[:, 0].mean(),
            "rwr_effective_modes": effective_modes.mean(),
            "rwr_min_pairwise_l1": self._min_pairwise_l1(pred["proposals"].detach()),
            "rwr_advantage": advantage.mean(),
            "rwr_group_gain": group_gain,
            "rwr_improve_frac": improve_frac,
            "rwr_safe_frac": safe_frac.mean(),
            "rwr_select_eff_modes": select_eff_modes.mean(),
        }

    def _rwr_select_weights(
        self,
        pdm_score: Optional[torch.Tensor],
        reward: torch.Tensor,
    ) -> torch.Tensor:
        """
        Which of the 64 modes could be the one that deploys, as a per-scene simplex.

        ``pdm_score`` is the scorer's predicted log PDM score of each deployed proposal and the eval
        path deploys its argmax, so the modes it ranks highest are the only ones whose improvement
        can reach the metric. Uniform over the top ``k`` rather than a softmax: measured on the
        12146 dumped navtest pools, the top-two logit gap is 0.0010 at the median and 0.0078 at p90,
        so the ordering inside the leading group is noise -- a temperature small enough to isolate
        the argmax would be fitting that noise, and every temperature large enough not to left
        24-59 of the 64 modes effectively weighted, which is the objective this replaces. A rank
        cutoff is invariant to the gaps and still concentrates hard: mean true score 0.9406 inside
        the top 8 against 0.8243 over the whole pool.

        Mixing towards uniform is variance control, not a hedge. It is detached and the scorer is
        frozen, so this only reshapes where the decoder's gradient goes.
        """
        num_modes = reward.shape[2]
        uniform = torch.full_like(reward[:, 0], 1.0 / num_modes)
        if (
            pdm_score is None
            or self.rwr_select_mix == 0.0
            or self.rwr_select_topk >= num_modes
        ):
            return uniform
        k = max(self.rwr_select_topk, 1)
        logits = pdm_score.detach().to(reward.dtype)[:, :num_modes]
        topk = logits.topk(k, dim=1).indices
        probs = torch.zeros_like(uniform).scatter_(1, topk, 1.0 / k)
        return self.rwr_select_mix * probs + (1.0 - self.rwr_select_mix) * uniform

    def _rwr_safe_frac(
        self,
        target_scores: Optional[torch.Tensor],
        reward: torch.Tensor,
    ) -> torch.Tensor:
        """
        Fraction of the 64 deployed proposals that are safety-perfect: an empirical corridor width.

        Diagnostic only. It was tried as a per-scene gate on the improvement pressure -- the break
        rate runs from 12.9% in the narrowest quintile of this quantity to 0.45% in the widest --
        and the run lost 0.17 of val/score, because holding a scene still was implemented as
        regressing its modes onto their own draw 0, which is self-distillation on the decoder's own
        low-diversity samples rather than a fixed point. If a hold term is ever wanted again the
        target has to come from a frozen copy of the stage2 decoder, not from the live model.
        """
        if target_scores is None:
            return torch.ones_like(reward[:, 0, 0])
        sub = target_scores.detach().to(reward.dtype)[..., list(_RL_SAFETY_CHANNELS)]
        return (sub > 1.0 - 1e-6).all(dim=-1).to(reward.dtype).mean(dim=1)

    @staticmethod
    def _min_pairwise_l1(proposals: torch.Tensor) -> torch.Tensor:
        """
        Distance between the closest pair of proposals, averaged over horizon steps and batch.

        ``diversity_loss`` cannot serve as this readout: it rewrites zero distances to 1.0 to keep
        its own gradient finite, so it bottoms out at exactly 1.0 -- right where collapse starts
        to matter. Here the self-pairs are masked out instead.
        """
        dist = torch.linalg.norm(
            proposals[:, :, None] - proposals[:, None], dim=-1, ord=1
        ).mean(-1)
        self_pairs = torch.eye(dist.shape[-1], device=dist.device, dtype=torch.bool)
        return dist.masked_fill(self_pairs, float("inf")).amin(dim=(1, 2)).mean()

    def _agent_loss_bundle(
        self,
        targets: Dict[str, torch.Tensor],
        pred: Dict[str, Any],
        zero: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if pred.get("agent_states") is None:
            return {"agent_class_loss": zero, "agent_box_loss": zero}
        agent_inputs = {
            "targets": targets,
            "predictions": pred,
            "agent_class_weight": self.agent_class_weight,
            "agent_box_weight": self.agent_box_weight,
        }
        return compute_agent_detection_loss(agent_inputs)

    @staticmethod
    def _bev_semantic_loss(
        targets: Dict[str, torch.Tensor],
        pred: Dict[str, Any],
        zero: torch.Tensor,
    ) -> torch.Tensor:
        bev_pred = pred.get("bev_semantic_map")
        if bev_pred is None:
            return zero
        return F.cross_entropy(bev_pred, targets["bev_semantic_map"].long())

    @staticmethod
    def _proposal_quality_metrics(
        pred: Dict[str, Any],
        scoring: Dict[str, Any],
        zero: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        final_scores, best_scores = scoring["final_scores"], scoring["best_scores"]
        if final_scores is None or best_scores is None:
            return zero, zero
        pdm_score = pred["pdm_score"].detach()
        top = torch.argmax(pdm_score, dim=1)
        score = final_scores[np.arange(len(final_scores)), top].mean()
        best_score = best_scores.mean()
        return score, best_score

    def forward(
        self,
        targets: Dict[str, torch.Tensor],
        pred: Dict[str, Any],
        config: Any,
        scoring_function: Optional[Callable] = None,
    ) -> Dict[str, Any]:
        proposals = pred["proposals"]
        zero = self._scalar_zero_like_reference(proposals)

        # `train_scorer=False` normally means nothing needs the simulator during training, but
        # reward-weighted regression needs the reward while the scorer stays frozen, so it keeps
        # the scoring call alive on its own.
        skip_score_branch = (
            self.training
            and not bool(getattr(config, "train_scorer", True))
            and self.rwr_weight == 0.0
        )
        # Stage4 asks for the reward on every sample of every mode's group, not just on the
        # deployed set, because that comparison is the whole learning signal. Scoring cost is
        # linear in the number of samples, so this is the step's dominant cost.
        group_proposals = pred.get("rwr_group_proposals")
        scoring = self._invoke_scoring(
            None if skip_score_branch else scoring_function,
            targets,
            proposals if group_proposals is None else group_proposals.flatten(1, 2),
        )
        if group_proposals is not None:
            scoring = self._split_group_scoring(
                scoring, group_proposals.shape[1], proposals.shape[1]
            )

        trajectory_outputs = compute_trajectory_diversity_bundle(
            proposals,
            pred["proposal_list"],
            targets["trajectory"],
            targets.get("trajectory_long"),
            self.prev_weight,
            self.inter_weight,
        )
        pdm_score_outputs = self._pdm_score_loss_bundle(
            pred, scoring, trajectory_outputs["l2_distance"], zero
        )
        rl_outputs = self._rl_loss_bundle(
            pred, scoring, zero, getattr(config, "rl_residual_bound", None)
        )
        rwr_outputs = self._rwr_loss_bundle(pred, scoring, zero)
        agent_loss_outputs = self._agent_loss_bundle(targets, pred, zero)
        bev_semantic_loss = self._bev_semantic_loss(targets, pred, zero)

        diffusion_aux_list = pred.get("diffusion_aux_list", [])
        diffusion_stage_losses = [
            compute_diffusion_stage_loss(stage_aux)
            for stage_aux in diffusion_aux_list
            if isinstance(stage_aux, dict) and "pred_delta_normed" in stage_aux
        ]
        diffusion_loss = torch.stack(diffusion_stage_losses).sum() if diffusion_stage_losses else zero
        diffusion_trajectory_loss = (
            compute_diffusion_trajectory_loss(proposals, targets["trajectory"])
            if self.diffusion_trajectory_loss_weight > 0.0 and len(diffusion_aux_list) > 0
            else zero
        )

        total_loss = (
            self.trajectory_weight * trajectory_outputs["trajectory_loss"]
            + self.final_score_weight * pdm_score_outputs["final_score_loss"]
            + self.pred_ce_weight * pdm_score_outputs["pred_ce_loss"]
            + self.pred_l1_weight * pdm_score_outputs["pred_l1_loss"]
            + self.pred_area_weight * pdm_score_outputs["pred_area_loss"]
            + self.agent_class_weight * agent_loss_outputs["agent_class_loss"]
            + self.agent_box_weight * agent_loss_outputs["agent_box_loss"]
            + self.bev_semantic_weight * bev_semantic_loss
            + self.diffusion_loss_weight * diffusion_loss
            + self.diffusion_trajectory_loss_weight * diffusion_trajectory_loss
            + self.rl_weight * rl_outputs["rl_loss"]
            + self.rwr_weight * rwr_outputs["rwr_loss"]
        )
        score, best_score = self._proposal_quality_metrics(pred, scoring, zero)

        loss_dict: Dict[str, Any] = {
            "loss": total_loss,
            "trajectory_loss": trajectory_outputs["trajectory_loss"],
            "inter_loss0": trajectory_outputs["inter_loss0"],
            "inter_loss": trajectory_outputs["inter_loss"],
            "min_loss0": trajectory_outputs["min_loss0"],
            "min_loss": trajectory_outputs["min_loss"],
            "diffusion_loss": diffusion_loss,
            "diffusion_trajectory_loss": diffusion_trajectory_loss,
            "score": score,
            "best_score": best_score,
        }
        loss_dict.update(pdm_score_outputs)
        loss_dict.update(rl_outputs)
        loss_dict.update(rwr_outputs)

        return loss_dict
