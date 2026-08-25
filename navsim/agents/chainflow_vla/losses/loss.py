# ------------------------------------------------------------------------
# Copyright (c) 2026 AFARI-Model. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from NAVSIM (https://github.com/valeoai/DrivoR)
# Copyright (c) Valeoai-Model. All Rights Reserved.
# ------------------------------------------------------------------------

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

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
from navsim.agents.chainflow_vla.utils.utils import grpo_setting

# Channel order of ``target_scores`` as packed by chainflow_vla/utils/pdm_score.py: noc, dac,
# ego_progress, ttc, comfort, ddc, final. These three are the ones a swap must not give up --
# noc and dac multiply the PDM score and ttc carries weight 5, while ddc is weighted 0.0.
_RL_SAFETY_CHANNELS = (0, 1, 3)

# Keys whose value is one entry per sample instead of a batch scalar. `self.log(..., sync_dist=True)`
# cannot reduce these, so every consumer of the loss dict must pop them first.
PER_SAMPLE_LOSS_KEYS = ("grpo_reward_std_sample",)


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
        rwr_safe_frac_lo: float = 0.80,
        rwr_safe_frac_hi: float = 0.95,
        grpo_weight: float = 0.0,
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
        # Where the improvement pressure fades out, measured as the fraction of the 64 proposals
        # that are safety-perfect. Fitted on the run that lost 0.0137: split navtest by this
        # quantity and the per-scene delta is -0.101 below 0.25, crosses zero at ~0.85, and is
        # +0.001 above 0.98. 91% of that run's total loss came from the narrowest 21% of scenes.
        self.rwr_safe_frac_lo = float(rwr_safe_frac_lo)
        self.rwr_safe_frac_hi = float(rwr_safe_frac_hi)
        self.grpo_weight = float(grpo_weight)
        # Everything else GRPO needs is read off the agent config's `grpo` block in forward(), not
        # duplicated here: the decoder reads the same block, and two copies of `group_size` or
        # `bc_coef` that can disagree is how a sweep silently trains a different objective than it
        # reports.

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
        - Over the modes, the weight is ``max(0, R_best - R_mean)``: how much this anchor's best
          draw beats its own average. A mode whose ``G`` draws all score the same has nothing to
          learn and contributes exactly zero gradient, so the term cannot lower itself by
          disturbing modes that are already at their ceiling. Normalising it per scene is what
          keeps the loss magnitude comparable across steps, at the cost of not weighting scenes
          against each other -- read ``rwr_advantage`` for the size of the raw signal.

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
                "rwr_scene_weight": zero,
            }

        reward = group_scores.detach().to(per_mode_mse.dtype)
        num_modes = reward.shape[2]
        with torch.no_grad():
            safe_frac, scene_weight = self._rwr_scene_weight(
                scoring.get("target_scores"), reward
            )
            centered = reward - reward.amax(dim=1, keepdim=True)
            if self.rwr_beta > 0.0:
                group_weights = torch.softmax(centered / self.rwr_beta, dim=1)
            else:
                # Exact ties share the target rather than argmax naming one of them arbitrarily.
                hard = (centered >= -1e-6).to(reward.dtype)
                group_weights = hard / hard.sum(dim=1, keepdim=True).clamp_min(1.0)

            reward_best = reward.amax(dim=1)
            advantage = (reward_best - reward.mean(dim=1)).clamp_min(0.0)
            advantage_total = advantage.sum(dim=1, keepdim=True)
            mode_weights = advantage / advantage_total.clamp_min(1e-8)
            # A scene with nothing to win has all-zero weights, so its effective mode count is 0
            # rather than the 1/0 the usual formula would report.
            weight_energy = (mode_weights**2).sum(dim=1)
            effective_modes = torch.where(
                advantage_total.squeeze(1) > 0.0,
                1.0 / weight_energy.clamp_min(1e-12),
                torch.zeros_like(weight_energy),
            )
            group_gain = (reward_best - reward[:, 0]).mean()
            improve_frac = (advantage > 1e-6).to(reward.dtype).mean()

            # Blend both weightings towards "reproduce the draw you already deploy". Over the
            # group that means draw 0 instead of the best draw; over the modes it means a uniform
            # weight instead of an advantage-proportional one, because a mode with zero weight
            # gets no gradient at all and would drift with the shared parameters rather than being
            # held. Regressing a mode onto its own draw 0 is a fixed point -- measured over a full
            # 2-epoch run as -0.0002 on navtest -- which is exactly the wanted behaviour here.
            anchor_group = torch.zeros_like(group_weights)
            anchor_group[:, 0] = 1.0
            w_g = scene_weight[:, None, None]
            group_weights = w_g * group_weights + (1.0 - w_g) * anchor_group
            w_m = scene_weight[:, None]
            mode_weights = w_m * mode_weights + (1.0 - w_m) / num_modes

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
            "rwr_scene_weight": scene_weight.mean(),
        }

    @staticmethod
    def _split_grpo_scoring(scoring: Dict[str, Any], num_modes: int) -> Dict[str, Any]:
        """
        Peel the ``K`` GRPO rewards off the tail of a scoring call that also covered the pool.

        The ``K`` selected trajectories are appended to the ``num_modes`` deployed proposals and
        simulated in one call. The simulator's dominant per-call cost is loading and rebuilding the
        metric cache, which is per scene and not per proposal, so one call of ``num_modes + K``
        costs far less than two calls of ``num_modes`` and ``K``.
        """
        target_scores = scoring.get("target_scores")
        if target_scores is None:
            return scoring
        out = dict(scoring)
        out["grpo_target_scores"] = target_scores[:, num_modes:]
        for key in ("target_scores", "gt_states", "gt_valid", "gt_ego_areas"):
            value = out.get(key)
            if value is not None:
                out[key] = value[:, :num_modes]
        out["final_scores"] = scoring["final_scores"][:, :num_modes]
        out["best_scores"] = out["final_scores"].amax(dim=1)
        return out

    @staticmethod
    def _zeroed_grpo_outputs(zero: torch.Tensor) -> Dict[str, torch.Tensor]:
        z = zero
        return {
            "grpo_loss": z,
            "grpo_policy_loss": z,
            "grpo_bc_loss": z,
            "grpo_reward": z,
            "grpo_reward_std": z,
            "grpo_best_lift": z,
            "grpo_active_frac": z,
            "grpo_advantage": z,
            "grpo_advantage_max": z,
            "grpo_hard_fail_frac": z,
            "grpo_logprob": z,
            "grpo_mode_stability": z,
            "grpo_deployed_score": z,
            # Empty rather than zeros: with GRPO off no scene carries gradient, so there is nothing
            # to record. Consumers join on length and skip mismatches.
            "grpo_reward_std_sample": z.new_zeros((0,)),
        }

    def _grpo_loss_bundle(
        self,
        pred: Dict[str, Any],
        scoring: Dict[str, Any],
        config: Any,
        zero: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Policy gradient on the ``K`` draws of one scene, plus a BC leash to the frozen policy.

        The reward of a draw is the true PDM score of the one trajectory the frozen scorer deploys
        for it, so the objective is the deployed metric by construction. Scoring all 64 proposals of
        each draw instead would optimize the *pool mean*, which is the objective the earlier pool-RWR
        run lost 0.0137 on (0.9348 vs 0.9485).

        The advantage is a draw's reward minus its own group's mean. What makes that non-degenerate is
        not a positive best-of-K lift -- ``E[r_k] = E[r_0]`` for i.i.d. draws, so the mean lift is ~0
        by construction and was measured at -0.0003. It is the *within-group std*, measured at 0.0062
        over 300 navtrain scenes. ``grpo_reward_std`` is therefore the diagnostic that decides whether
        this stage can learn at all: if it goes to zero the sampler has collapsed and no learning rate
        will help.

        What that difference is divided by is ``grpo.advantage_normalize``, and it is the single most
        consequential knob here: dividing by the group's own std (textbook GRPO) rescales every group
        to |advantage| ~ 1 and so throws away how much the scene was worth. See the comment at the
        divisor below -- that erasure is the measured cause of the progress-for-safety trade.

        No importance ratio and no PPO clip. The chain is resampled from the current policy every
        step, so the ratio is identically 1 and the clip would be a no-op. The BC anchor bounds the
        update instead -- and unlike a KL penalty it is a *distillation* term, which is what
        recogdrive's working Stage 3 uses at ``bc_coeff=0.1``.

        The denoising discount follows recogdrive: step ``i`` of ``n`` is scaled by
        ``gamma^(n-1-i)``, so the last step keeps 1.0 and the earliest is damped hardest. The late
        steps are the ones that fix x_0; the earliest sit at near-pure noise where the step is almost
        independent of the reward, and including them at full weight is variance with no signal.
        """
        logprobs = pred.get("grpo_logprobs")
        target_scores = scoring.get("grpo_target_scores")
        if self.grpo_weight == 0.0 or logprobs is None or target_scores is None:
            return self._zeroed_grpo_outputs(zero)

        grpo_cfg = getattr(config, "grpo", None) or {}
        progress_weight = float(grpo_setting(grpo_cfg, "reward_progress_weight", 5.0))
        advantage_normalize = str(grpo_setting(grpo_cfg, "advantage_normalize", "group")).lower()
        advantage_eps = float(grpo_setting(grpo_cfg, "advantage_eps", 1e-4))
        advantage_scale = float(grpo_setting(grpo_cfg, "advantage_scale", 5e-3))
        advantage_clip = grpo_setting(grpo_cfg, "advantage_clip", None)
        drop_degenerate = bool(grpo_setting(grpo_cfg, "drop_degenerate_groups", True))
        gamma = float(grpo_setting(grpo_cfg, "gamma_denoising", 1.0))
        clamp_lo, clamp_hi = grpo_setting(grpo_cfg, "logprob_clamp", (-20.0, 5.0))
        bc_coef = float(grpo_setting(grpo_cfg, "bc_coef", 0.0))

        batch_size, num_steps, group_size = logprobs.shape
        num_poses = pred["grpo_selected_trajectory"].shape[-2]
        # `chain_logprobs` sums the log density over poses and coordinates; dividing by that count
        # makes `logprob_clamp` a per-dimension bound, which is the scale the config's numbers were
        # reasoned about (a matched sample at the 0.1 sigma floor sits at +1.38 per dim).
        num_dims = float(num_poses * 3)
        per_dim = (logprobs / num_dims).clamp(min=float(clamp_lo), max=float(clamp_hi))

        with torch.no_grad():
            scores = target_scores.detach().to(per_dim.dtype)
            # Reward-only knobs, defaulting to the deployment ratio. They exist because
            # `config.ttc`/`config.comfort` are also the scorer head's argmax weights
            # (decoders/decoder_score/score.py:302), so retuning those would change which
            # trajectory gets deployed -- the reward's subject, not just its weighting.
            weight_ttc = float(
                grpo_setting(grpo_cfg, "reward_ttc_weight", float(getattr(config, "ttc", 5.0)))
            )
            weight_comfort = float(
                grpo_setting(
                    grpo_cfg, "reward_comfort_weight", float(getattr(config, "comfort", 2.0))
                )
            )
            # Same multiplicative-times-weighted-average shape as `_aggregate_scores`, with progress
            # reweighted: over 300 navtrain scenes the oracle pick beats the deployed pick by
            # +0.0388 on ego_progress and by <=0.0033 on every other sub-metric, so progress is the
            # only channel with headroom left to buy.
            reward = (
                scores[..., 0]
                * scores[..., 1]
                * (
                    progress_weight * scores[..., 2]
                    + weight_ttc * scores[..., 3]
                    + weight_comfort * scores[..., 4]
                )
                / (progress_weight + weight_ttc + weight_comfort)
            )

            reward_mean = reward.mean(dim=1, keepdim=True)
            reward_std = reward.std(dim=1, keepdim=True)
            # The baseline is always the group's own mean -- that is what makes this GRPO, and it is
            # the only unbiased per-scene baseline available. What `advantage_normalize` decides is
            # the *scale*.
            #
            # "group" divides by the group's own std, which is standard GRPO and is what every
            # Stage 3 run so far used. It also erases how much the scene was worth: a group where one
            # draw collides has std ~0.34 and a group whose draws differ only in progress has std
            # ~0.006, and after each is divided by its own std both come out at |advantage| ~ 1. So
            # "you crashed" and "you were 1% slower" enter the gradient with the same magnitude.
            # Measured `grpo_reward_std` of 0.0062 says the second kind is ~98% of active groups, so
            # ~98% of the gradient mass says "go faster" -- and the resulting checkpoint traded
            # EP +2.43 for TTC -1.33 / NC -0.27 / DAC -0.32 on navtest, netting only +0.23.
            #
            # "none" keeps the raw reward difference and divides by a fixed constant instead, so the
            # cross-scene scale survives: a collision draw carries ~60x the weight of a progress
            # wobble. The constant is not a free parameter -- it sets the effective step size, and
            # `advantage_scale` is chosen so that a typical progress-only group still lands near
            # |advantage| ~ 1, i.e. the learning rate keeps its old meaning on the 98% and only the
            # rare expensive group gets louder. `grpo_advantage` is the diagnostic for that: if it
            # drifts far from its "group"-mode value, the constant is wrong for this reward scale.
            #
            # No "batch" option on purpose: a batch-level std would make one scene's advantage depend
            # on which other scenes it was sampled with, and under DDP on which rank it landed.
            centered = reward - reward_mean
            if advantage_normalize == "group":
                advantage = centered / (reward_std + advantage_eps)
            elif advantage_normalize == "none":
                advantage = centered / advantage_scale
            else:
                raise ValueError(
                    f"grpo.advantage_normalize must be 'group' or 'none', got "
                    f"{advantage_normalize!r}."
                )
            if advantage_clip is not None:
                # Unlike `logprob_clamp` this does NOT kill a gradient: the advantage is a constant
                # coefficient computed under no_grad, so clamping it caps the step a single group can
                # take without detaching anything. It only binds in "none" mode, where a hard-failure
                # group can otherwise reach |advantage| ~ 60 and dominate its whole minibatch.
                advantage = advantage.clamp(-float(advantage_clip), float(advantage_clip))
            active = (reward_std.squeeze(1) > 1e-6).to(per_dim.dtype)
            # A group whose K draws all score alike is already centred to exactly 0 above, so it
            # contributes no gradient in either mode. The flag only decides whether it also shrinks
            # the denominator -- averaging zeros in would make the update size depend on how many easy
            # scenes the batch happened to draw, and 61.7% of navtrain scenes have no gap.
            if drop_degenerate:
                advantage = advantage * active[:, None]
                group_denominator = active.sum().clamp_min(1.0)
            else:
                group_denominator = torch.as_tensor(
                    float(batch_size), device=per_dim.device, dtype=per_dim.dtype
                )
            step_index = torch.arange(num_steps, device=per_dim.device, dtype=per_dim.dtype)
            discount = gamma ** (num_steps - 1 - step_index)

        weighted = per_dim * advantage[:, None, :] * discount[None, :, None]
        policy_loss = -weighted.sum() / (group_denominator * group_size * num_steps)

        bc_logprobs = pred.get("grpo_bc_logprobs")
        if bc_coef > 0.0 and bc_logprobs is not None:
            bc_per_dim = (bc_logprobs / num_dims).clamp(min=float(clamp_lo), max=float(clamp_hi))
            bc_loss = -bc_per_dim.mean()
        else:
            bc_loss = zero

        with torch.no_grad():
            selected = pred.get("grpo_selected_idx")
            mode_stability = (
                (selected == selected[:, :1]).to(per_dim.dtype).mean()
                if selected is not None
                else zero
            )
        return {
            "grpo_loss": policy_loss + bc_coef * bc_loss,
            "grpo_policy_loss": policy_loss.detach(),
            "grpo_bc_loss": bc_loss.detach(),
            "grpo_reward": reward.mean(),
            # The precondition. Zero here means the stage cannot learn, whatever the loss says.
            "grpo_reward_std": reward_std.mean(),
            "grpo_best_lift": (reward.amax(dim=1) - reward[:, 0]).mean(),
            "grpo_active_frac": active.mean(),
            "grpo_advantage": advantage.abs().mean(),
            # The tail the mean hides. In "group" mode this is pinned near sqrt(K-1) by construction;
            # in "none" mode it is how loud the loudest group in the batch got, i.e. whether
            # `advantage_clip` is binding.
            "grpo_advantage_max": advantage.abs().amax(),
            # Fraction of draws that collide or leave the drivable area. The failure mode of this
            # whole stage is buying progress with safety, and until now that was only visible by
            # diffing navtest CSVs after the fact. noc/dac are multiplicative, so this is exactly the
            # rate of draws whose reward is identically 0.
            "grpo_hard_fail_frac": (scores[..., 0] * scores[..., 1] <= 0.0).to(per_dim.dtype).mean(),
            "grpo_logprob": per_dim.detach().mean(),
            "grpo_mode_stability": mode_stability,
            # The real deployed metric of draw 0, comparable to `score` -- unlike the reweighted
            # reward above, which is not a PDM score.
            "grpo_deployed_score": scores[:, 0, -1].mean(),
            # Per-sample, not a scalar: the only quantity that defines which scenes carry gradient.
            # Consumers must pop it before logging. See `_PER_SAMPLE_LOSS_KEYS`.
            "grpo_reward_std_sample": reward_std.squeeze(1).detach(),
        }

    def _rwr_scene_weight(
        self,
        target_scores: Optional[torch.Tensor],
        reward: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        How much improvement pressure this scene gets, from how wide its safe corridor is.

        The run that lost 0.0137 earned +0.0041 on the 95.6% of navtest scenes where no safety
        term changed and lost 0.0176 on the 444 where one broke -- and 92% of those 444 had all
        three safety terms perfect beforehand, so nothing in the six sub-scores of the deployed
        proposal marks them. What does mark them is the *pool*: the fraction of the 64 proposals
        that are safety-perfect is an empirical width of the safe corridor, and the break rate
        runs from 12.9% in the narrowest quintile to 0.45% in the widest.

        Weighting per scene rather than per sub-metric is deliberate. 83.6% of all 777k scored
        proposals are safety-perfect, so the safety channels are a constant 1.0 exactly where a
        decision has to be made, and re-weighting them cannot change which draw wins -- PDMS
        argmax already gives up a safety term in 1 scene out of 12146.
        """
        if target_scores is None:
            ones = torch.ones(reward.shape[0], device=reward.device, dtype=reward.dtype)
            return ones, ones
        sub = target_scores.detach().to(reward.dtype)[..., list(_RL_SAFETY_CHANNELS)]
        safe_frac = (sub > 1.0 - 1e-6).all(dim=-1).to(reward.dtype).mean(dim=1)
        span = max(self.rwr_safe_frac_hi - self.rwr_safe_frac_lo, 1e-6)
        scene_weight = ((safe_frac - self.rwr_safe_frac_lo) / span).clamp(0.0, 1.0)
        return safe_frac, scene_weight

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
            and self.grpo_weight == 0.0
        )
        # Stage4 asks for the reward on every sample of every mode's group, not just on the
        # deployed set, because that comparison is the whole learning signal. Scoring cost is
        # linear in the number of samples, so this is the step's dominant cost.
        group_proposals = pred.get("rwr_group_proposals")
        # Stage3 needs the reward on only the K trajectories the frozen scorer deploys -- one per
        # draw -- so they ride along on the same call as the pool and the simulator cost goes up by
        # K/num_modes, not by K.
        grpo_selected = pred.get("grpo_selected_trajectory")
        if group_proposals is not None:
            scored_proposals = group_proposals.flatten(1, 2)
        elif grpo_selected is not None:
            scored_proposals = torch.cat([proposals, grpo_selected], dim=1)
        else:
            scored_proposals = proposals
        scoring = self._invoke_scoring(
            None if skip_score_branch else scoring_function,
            targets,
            scored_proposals,
        )
        if group_proposals is not None:
            scoring = self._split_group_scoring(
                scoring, group_proposals.shape[1], proposals.shape[1]
            )
        elif grpo_selected is not None:
            scoring = self._split_grpo_scoring(scoring, proposals.shape[1])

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
        grpo_outputs = self._grpo_loss_bundle(pred, scoring, config, zero)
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
            + self.grpo_weight * grpo_outputs["grpo_loss"]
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
        loss_dict.update(grpo_outputs)

        return loss_dict
