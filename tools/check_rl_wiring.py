"""
Wiring check for the RL selector stage. CPU only, no data, no checkpoint, seconds.

Four things are worth verifying mechanically because getting any of them wrong is silent:

1. The residual head is zero-initialised, so before the first optimizer step the selection
   logit is *bit-identical* to the stage2 scorer. That is the rollback guarantee -- the
   score cannot start below 94.85.
2. |correction| never exceeds rl_residual_bound, whatever the head weights become.
3. The frozen model receives no gradient and stays in eval mode inside train().
4. The reward term is *satisfiable*: it is exactly zero once the selection is already good,
   exactly zero when the bound cannot deliver the swap, touches only the two proposals being
   swapped where it is active, and optimising it moves the argmax onto a better proposal
   without saturating the bound. The listwise cross-entropy this replaced satisfied none of
   the first three and lost 1.6 PDMS on navtest.
5. The safety guard actually binds: a proposal that beats the frozen scorer's own pick on
   aggregate reward but regresses noc, dac or ttc is never the one promoted. Run 2 lost 0.0043
   PDMS to exactly that swap while every plumbing check above passed.

Passing this means the plumbing is right, not that the objective works. It has no held-out
set, and its base logits are synthetic, so it cannot see a generalisation failure.

Run:
    bash tools/run_check_rl_wiring.sh
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf, open_dict

from navsim.agents.chainflow_vla.chainflow_vla_model import ChainFlowVLAModel
from navsim.agents.chainflow_vla.decoders.decoder_score.score import ScoreDecoder
from navsim.agents.chainflow_vla.losses.loss import ChainFlowVLALoss

REPO = Path(__file__).resolve().parents[1]
BATCH, PROPOSALS = 4, 64


def load_config(agent: str):
    config_dir = str(REPO / "navsim/planning/script/config/training")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg = compose(config_name="default_training", overrides=[f"agent={agent}"])
    return cfg.agent


def sensorless(agent_config):
    """No cameras, no lidar: the backbones are skipped, so the model builds on a laptop."""
    config = OmegaConf.create(OmegaConf.to_container(agent_config, resolve=False))
    with open_dict(config):
        for key in ("cam_f0", "cam_l0", "cam_l1", "cam_l2", "cam_r0", "cam_r1", "cam_r2", "cam_b0"):
            config[key] = []
        config["lidar_pc"] = []
    return config


def scorer_inputs(config, generator: torch.Generator):
    return {
        "proposals": torch.randn(
            BATCH, PROPOSALS, config.num_poses, 3, generator=generator
        ),
        "scene_features": torch.randn(BATCH, 16, config.tf_d_model, generator=generator),
        "ego_token": torch.randn(BATCH, 1, config.tf_d_model, generator=generator),
    }


def sub_rewards(reward: torch.Tensor) -> torch.Tensor:
    """``target_scores`` in the order the real scorer packs it: noc, dac, progress, ttc,
    comfort, ddc, final. Everything the safety guard reads is 1.0, so nothing is a
    regression and the guard is a no-op -- which is what checks 1-4 want."""
    sub = torch.ones(BATCH, PROPOSALS, 7)
    sub[..., 2] = reward
    sub[..., 6] = reward
    return sub


def check_zero_init_and_bound(config) -> None:
    print("=" * 78)
    print("CHECK 1/2  zero-init identity and the residual bound")
    print("=" * 78)
    generator = torch.Generator().manual_seed(0)
    decoder = ScoreDecoder(config).eval()
    inputs = scorer_inputs(config, generator)

    with torch.no_grad():
        output = decoder(**inputs)
    base, score = output["pdm_score_base"], output["pdm_score"]
    identical = bool(torch.equal(base, score))
    print(f"  bound c = {decoder.rl_residual_bound}")
    print(f"  at init, pdm_score is bit-identical to pdm_score_base: {identical}")
    print(f"  max |correction| at init: {(score - base).abs().max().item():.3e}")

    # A trained head is not a small head, so push the weights far past anything training
    # would reach and confirm tanh still holds the line.
    with torch.no_grad():
        for parameter in decoder.rl_residual_head.parameters():
            parameter.normal_(0.0, 50.0)
        output = decoder(**inputs)
    correction = (output["pdm_score"] - output["pdm_score_base"]).abs()
    print(f"  max |correction| with weights ~N(0, 50): {correction.max().item():.6f}")
    print(f"  within bound: {bool(correction.max() <= decoder.rl_residual_bound + 1e-6)}")
    assert identical
    assert correction.max() <= decoder.rl_residual_bound + 1e-6


def check_freeze_and_eval_mode(agent_config) -> None:
    print()
    print("=" * 78)
    print("CHECK 3  what train() leaves trainable, and in which mode")
    print("=" * 78)
    model = ChainFlowVLAModel(sensorless(agent_config.config))

    # The mode as built, with nobody calling train(). This is the mode training actually
    # runs in: Lightning >= 2.2 does not call LightningModule.train() at the start of fit.
    # An earlier version of this check called model.train() first and so passed while the
    # real run trained the whole model in train mode -- proposals came from the one-step
    # reconstruction of a GT-noised sample instead of the DDIM sampler, which showed up as
    # a nonzero diffusion_loss and an oracle 0.04 below the eval-path oracle.
    as_built = [name for name, module in model.named_modules() if module.training]
    print(f"  modules in train mode as built, before any train() call: {len(as_built)}")
    for name in as_built:
        print(f"    {name or '<root>'}")
    assert all(name.startswith("score_decoder.rl_residual_head") for name in as_built)

    model.train()

    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    total = sum(p.numel() for p in model.parameters())
    trainable_numel = sum(p.numel() for p in model.parameters() if p.requires_grad)
    in_train_mode = [name for name, module in model.named_modules() if module.training]
    print(f"  trainable tensors: {len(trainable)} / {len(list(model.parameters()))}")
    print(f"  trainable params: {trainable_numel} / {total}  ({100 * trainable_numel / total:.3f}%)")
    print(f"  modules left in train mode after model.train(): {len(in_train_mode)}")
    for name in in_train_mode:
        print(f"    {name or '<root>'}")
    assert all(name.startswith("score_decoder.rl_residual_head") for name in trainable)
    assert all(name.startswith("score_decoder.rl_residual_head") for name in in_train_mode)

    model.eval()
    assert not any(module.training for module in model.modules())
    print("  model.eval() puts the residual head back in eval mode: True")


def check_gradient_and_optimisation(agent_config) -> None:
    print()
    print("=" * 78)
    print("CHECK 4  the reward term's gradient, and what it can reach")
    print("=" * 78)
    config = agent_config.config
    loss_kwargs = OmegaConf.to_container(agent_config.loss, resolve=True)
    loss_module = ChainFlowVLALoss(**loss_kwargs)
    hinge_only = ChainFlowVLALoss(**{**loss_kwargs, "rl_anchor_weight": 0.0})
    generator = torch.Generator().manual_seed(1)
    decoder = ScoreDecoder(config).eval()
    inputs = scorer_inputs(config, generator)
    bound = decoder.rl_residual_bound
    zero = torch.zeros(())
    rows = torch.arange(BATCH)

    # The base logit has to be synthetic. pdm_score is log(12 * predicted PDMS), so on the
    # trained model its within-scene spread is ~0.3, while a freshly initialised decoder is
    # ~10x wider. The reachability gate is defined relative to 2 * bound, so at the untrained
    # scale no scene is ever reachable, the term is identically zero and the whole check
    # passes vacuously. Only the base is replaced -- the residual head, the tanh and the
    # bound below are the real ones.
    base = 0.3 * torch.rand(BATCH, PROPOSALS, generator=generator)
    # The reward needs the tie structure the real one has: ~22.6 of the 64 proposals sit
    # within 1e-3 of the oracle on navtest, and the rest are spread far below (mean of 64 is
    # 0.824 against an oracle of 0.995). Drawing 64 independent uniforms instead leaves the
    # tie band with a single member, so almost no scene is ever both good and reachable and
    # the check has nothing to exercise.
    reward = 0.5 + 0.45 * torch.rand(BATCH, PROPOSALS, generator=generator)
    tie_group = torch.rand(BATCH, PROPOSALS, generator=generator) < 20.0 / PROPOSALS
    reward = torch.where(
        tie_group, 0.995 - 1e-4 * torch.rand(BATCH, PROPOSALS, generator=generator), reward
    )
    scoring = {
        "final_scores": reward,
        "best_scores": reward.amax(dim=1),
        "target_scores": sub_rewards(reward),
    }

    def scored(base_logit: torch.Tensor) -> Dict[str, torch.Tensor]:
        output = decoder(**inputs)
        correction = output["pdm_score"] - output["pdm_score_base"]
        return {"pdm_score": base_logit + correction, "pdm_score_base": base_logit}

    # 4a. The term is exactly zero once the selection is already in the tie band. This is the
    # property the listwise cross-entropy lacked: it demanded policy -> softmax(R / tau),
    # which a bounded correction can never reach, so it pushed forever and saturated the tanh
    # in 1/5 of an epoch.
    satisfied = hinge_only._rl_loss_bundle(
        {"pdm_score": reward.clone(), "pdm_score_base": base}, scoring, zero, bound
    )
    print(f"  selection already in the tie band -> hinge {satisfied['rl_hinge'].item():.3e}, "
          f"active_frac {satisfied['rl_active_frac'].item():.3f}, "
          f"swap_frac {satisfied['rl_swap_frac'].item():.3f}")
    assert satisfied["rl_hinge"].item() == 0.0
    assert satisfied["rl_swap_frac"].item() == 1.0

    # 4b. Nothing reachable -> no gradient at all, rather than a permanent pull on a swap the
    # bound cannot deliver. Put every good proposal a full logit below every bad one, which is
    # ~16x the slack the gate allows.
    good_mask = reward >= (reward.amax(dim=1, keepdim=True) - loss_module.rl_tie_band)
    far = torch.where(good_mask, torch.zeros_like(base), torch.ones_like(base))
    logit = far.clone().requires_grad_(True)
    unreachable = hinge_only._rl_loss_bundle(
        {"pdm_score": logit, "pdm_score_base": far}, scoring, zero, bound
    )
    print(f"  good proposals one full logit below the bad ones (slack "
          f"{(2 * bound - loss_module.rl_margin) * loss_module.rl_reach_fraction:.3f}) -> "
          f"active_frac {unreachable['rl_active_frac'].item():.3f}, "
          f"hinge {unreachable['rl_hinge'].item():.3e}")
    assert unreachable["rl_active_frac"].item() == 0.0
    assert unreachable["rl_hinge"].item() == 0.0

    # 4c. Where it is active, the gradient touches exactly two proposals per scene: down on
    # the one being selected, up on the good one being lifted past it.
    logit = base.clone().requires_grad_(True)
    bundle = hinge_only._rl_loss_bundle(
        {"pdm_score": logit, "pdm_score_base": base}, scoring, zero, bound
    )
    (gradient,) = torch.autograd.grad(bundle["rl_loss"], logit)
    touched = (gradient != 0).sum(dim=1)
    active = touched > 0
    selected = base.argmax(dim=1)
    print(f"  active scenes: {int(active.sum())} / {BATCH} "
          f"(active_frac {bundle['rl_active_frac'].item():.3f})")
    print(f"  proposals receiving gradient per active scene: {touched[active].tolist()}")
    print(f"  gradient on the currently selected proposal: "
          f"{[round(v, 5) for v in gradient[rows, selected][active].tolist()]}  (must be > 0)")
    assert int(active.sum()) > 0, "no active scene: the toy cannot exercise the term"
    assert (touched[active] == 2).all()
    assert (gradient[rows, selected][active] > 0).all()
    assert (gradient[active].amin(dim=1) < 0).all()

    optimizer = torch.optim.AdamW(decoder.rl_residual_head.parameters(), lr=1e-3)
    for _ in range(400):
        optimizer.zero_grad()
        loss_module._rl_loss_bundle(scored(base), scoring, zero, bound)["rl_loss"].backward()
        optimizer.step()

    with torch.no_grad():
        final = scored(base)
        after = loss_module._rl_loss_bundle(final, scoring, zero, bound)
    selected_before = reward.gather(1, base.argmax(1, keepdim=True)).squeeze(1)
    selected_after = reward.gather(1, final["pdm_score"].argmax(1, keepdim=True)).squeeze(1)
    # What the gate admits: the best reward among proposals whose base-logit deficit against
    # the leader is inside the same slack the loss uses.
    slack = (2 * bound - loss_module.rl_margin) * loss_module.rl_reach_fraction
    reachable = torch.stack(
        [reward[b][base[b] >= base[b].max() - slack].max() for b in range(BATCH)]
    )
    correction = (final["pdm_score"] - final["pdm_score_base"]).abs()
    print(f"  reward at argmax before: {[round(v.item(), 4) for v in selected_before]}")
    print(f"  reward at argmax after : {[round(v.item(), 4) for v in selected_after]}")
    print(f"  reachable within 2c    : {[round(v.item(), 4) for v in reachable]}")
    print(f"  oracle (unbounded)     : {[round(v.item(), 4) for v in reward.amax(1)]}")
    print(f"  mean gain: {(selected_after - selected_before).mean().item():+.4f}")
    print(f"  swap_frac {after['rl_swap_frac'].item():.3f}, "
          f"active_frac {after['rl_active_frac'].item():.3f}, "
          f"hinge {after['rl_hinge'].item():.3e}, anchor {after['rl_anchor'].item():.3e}")
    print(f"  max |correction| after training: {correction.max().item():.6f}  (c = {bound})")
    assert (selected_after >= selected_before).all()
    assert (selected_after <= reachable + 1e-6).all()
    # The number that exposed both failed objectives. The advantage baseline drove 95% of
    # corrections to +/-bound; the cross-entropy pinned the mean at 91% of it for ~6900 steps.
    # A satisfiable term must leave the correction well short of the bound.
    saturated = (correction > 0.99 * bound).float().mean()
    print(f"  corrections saturated at the bound: {saturated.item():.3f}  (must stay low)")
    print(f"  mean |correction|: {after['rl_residual'].item():.4f}  "
          f"(the failed run pinned this at 0.0456 = 0.91c)")
    assert saturated.item() < 0.5
    # Threshold at 0.8c, not lower: 400 steps of a 264k head on four fixed scenes overfits
    # them hard, so the toy's mean sits higher than a real run's would. This is here to catch
    # the 0.91c pathology, not to certify a healthy value.
    assert after["rl_residual"].item() < 0.8 * bound
    print("  VERDICT: the term moves the argmax to the best reachable proposal, stops there,")
    print("           and does not saturate the bound getting there")


def check_safety_guard(agent_config) -> None:
    """
    Three proposals per scene, hand-built so the guard has exactly one thing to decide:

    - ``ref`` (index 0) is what the frozen scorer picks: highest base logit, ttc intact, but a
      reward of 0.90 against an oracle of 0.995, so the term wants to swap away from it.
    - ``trap`` (index 1) has oracle reward and the highest base logit among the good ones, so
      it is what the term promotes by default -- and it gets there with ttc = 0.
    - ``keep`` (index 2) has oracle reward, ttc intact, and a slightly lower base logit.

    Both are inside the reachability slack, so the only thing separating them is the guard.
    Without it the term promotes ``trap``; that is the +0.003 progress / -0.007 ttc trade that
    cost run 2 0.0043 PDMS on navtest, reproduced in four scenes.
    """
    print()
    print("=" * 78)
    print("CHECK 5  the safety guard: a swap may not give up noc, dac or ttc")
    print("=" * 78)
    loss_kwargs = OmegaConf.to_container(agent_config.loss, resolve=True)
    bound = float(agent_config.config.rl_residual_bound)
    margin, reach = loss_kwargs["rl_margin"], loss_kwargs["rl_reach_fraction"]
    slack = (2.0 * bound - margin) * reach
    zero, rows = torch.zeros(()), torch.arange(BATCH)
    ref, trap, keep = 0, 1, 2

    generator = torch.Generator().manual_seed(3)
    base = 0.1 * torch.rand(BATCH, PROPOSALS, generator=generator)
    base[:, ref] = 0.30
    base[:, trap] = 0.30 - 0.2 * slack
    base[:, keep] = 0.30 - 0.4 * slack
    reward = 0.5 + 0.4 * torch.rand(BATCH, PROPOSALS, generator=generator)
    reward[:, ref] = 0.90
    reward[:, trap] = 0.995
    reward[:, keep] = 0.995
    sub = sub_rewards(reward)
    sub[:, trap, 3] = 0.0
    scoring = {"final_scores": reward, "best_scores": reward.amax(dim=1), "target_scores": sub}

    def gradient_of(guard: bool) -> torch.Tensor:
        module = ChainFlowVLALoss(
            **{**loss_kwargs, "rl_anchor_weight": 0.0, "rl_safety_guard": guard}
        )
        logit = base.clone().requires_grad_(True)
        bundle = module._rl_loss_bundle(
            {"pdm_score": logit, "pdm_score_base": base}, scoring, zero, bound
        )
        print(f"  guard={str(guard):5s} -> active_frac {bundle['rl_active_frac'].item():.3f}, "
              f"swap_frac {bundle['rl_swap_frac'].item():.3f}, "
              f"safe_frac {bundle['rl_safe_frac'].item():.3f}, "
              f"hinge {bundle['rl_hinge'].item():.3e}")
        assert bundle["rl_active_frac"].item() == 1.0, "the toy failed to activate the term"
        (gradient,) = torch.autograd.grad(bundle["rl_loss"], logit)
        return gradient

    # Descent moves a proposal up where the gradient is negative, so the promoted proposal is
    # the argmin. Asserting on that rather than on the outcome of a training loop keeps this
    # deterministic.
    off = gradient_of(False)
    assert (off.argmin(dim=1) == trap).all(), "the toy does not reproduce the unsafe swap"
    print(f"  without the guard the promoted proposal is index {trap} (ttc = 0)")

    on = gradient_of(True)
    promoted = on.argmin(dim=1)
    print(f"  with the guard the promoted proposal is {promoted.tolist()} "
          f"(index {keep}, ttc = 1)")
    print(f"  gradient on the ttc = 0 proposal: "
          f"{[round(v, 6) for v in on[:, trap].tolist()]}  (must be >= 0)")
    assert (promoted == keep).all()
    assert (on[:, keep] < 0).all()
    assert (on[:, trap] >= 0).all()
    assert (on[rows, ref] > 0).all()
    print("  VERDICT: the guard rules the ttc-regressing proposal out of the target set and")
    print("           never pushes it up, while still demoting the scorer's own bad pick")


def main() -> None:
    os.chdir(REPO)
    # Module init draws from the global RNG, so without this the base logits -- and with
    # them how much of the bound each scene can use -- differ from run to run.
    torch.manual_seed(0)
    agent_config = load_config("chainflow_vla_stage3_rl")
    check_zero_init_and_bound(agent_config.config)
    check_freeze_and_eval_mode(agent_config)
    check_gradient_and_optimisation(agent_config)
    check_safety_guard(agent_config)
    print()
    print("all checks passed")


if __name__ == "__main__":
    main()
