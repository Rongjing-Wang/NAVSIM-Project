"""
Wiring check for the stage4 reward-weighted-regression stage. CPU only, no data, no
checkpoint, seconds.

Stage 4 replaces the diffusion decoder's training target: each of the 64 modes draws G
trajectories from its own frozen AR anchor and denoises towards the best-rewarded one instead of
towards the human trajectory. Six things are worth verifying mechanically because getting any of
them wrong is silent, and two of them have already cost a full run:

1. The eval path is untouched, so an untrained stage4 checkpoint reproduces stage2 exactly.
   That is the rollback guarantee: the score cannot start below 94.85.
2. The comparison group is one anchor's G draws, and those draws are actually different. Group 0
   must be the deployment sampler's output, because that is the set the frozen scorer selects
   from and the set `train/score` reports. If the G draws were identical there would be nothing
   to rank and the objective would be a fixed point -- which is exactly what run 1 was, ranking
   the 64 modes against each other: each mode is conditioned on its own anchor, so that ranks
   *conditionings*, and a per-mode target cannot express "be the other conditioning". Two epochs
   of it moved navtest by -0.0002.
3. The reward stays aligned with the sample it was earned on through the flatten/reshape that
   the single simulator call needs, the weights are non-negative and normalised, and a mode whose
   G draws all tie contributes exactly zero. Non-negativity is not cosmetic: a signed advantage
   would ask the network to *maximise* the denoising MSE on below-average samples, which is
   unbounded. The gradient also has to stay inside the modes the frozen scorer would deploy:
   the deployed number is the score of the one proposal it selects, and on the epoch-0 checkpoint
   of the unweighted objective 86% of the 0.00828 navtest loss was selection, not the pool.
4. Only the diffusion decoder is trainable, and the AR anchors in particular are frozen --
   they are what keeps the 64 outputs distinct, and they are the conditioning each group is
   drawn from.
5. Optimising the objective moves the rewarded mode towards the rewarded *draw* specifically.
   If the loss fell equally on every mode and every draw this would be self-distillation with no
   policy improvement in it.
6. The model is *constructed* in the right mode, because Lightning >= 2.2 does not call
   LightningModule.train() at the start of fit. Dropout left live in the frozen AR path moves
   the anchors by ~0.05 m, which is (2) again by a different route.
7. Every trainable tensor still receives a gradient under AMP. The no_grad sampler and the
   training pass share one autocast region, and autocast caches the fp16 copy of every
   nn.Linear weight: the copies made under no_grad carry no grad_fn, so the training pass
   inherits them and the gradient never reaches the fp32 parameter. Runs 1 and 2 both trained
   51 of the decoder's 265 tensors -- only the norm and embedding ones, which autocast does not
   cast -- while reporting a perfectly healthy loss. This is also what DDP was reporting as
   unused parameters.

Passing this means the plumbing is right, not that the objective works. There is no held-out
set here and the reward is synthetic, so it cannot see a generalisation failure -- the
selector stage's check passed while three objectives lost PDMS on navtest, and run 1 of this
stage passed the equivalent of every check here while learning nothing.

Run:
    bash tools/run_check_rwr_wiring.sh
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
from omegaconf import OmegaConf, open_dict

from check_rl_wiring import load_config, sensorless

from navsim.agents.chainflow_vla.chainflow_vla_model import ChainFlowVLAModel
from navsim.agents.chainflow_vla.decoders.decoder_traj.decoder_traj import TrajectoryDecoder
from navsim.agents.chainflow_vla.losses.loss import ChainFlowVLALoss

BATCH = 3


def decoder_inputs(config, generator: torch.Generator) -> Dict[str, torch.Tensor]:
    d_model = config.tf_d_model
    return {
        "ego_token": torch.randn(BATCH, 1, d_model, generator=generator),
        "scene_features": torch.randn(BATCH, 16, d_model, generator=generator),
        "ego_status_last": torch.randn(BATCH, 11, generator=generator),
        "vlm_hidden_state": torch.randn(
            BATCH, 8, config.diffusion_vlm_hidden_dim, generator=generator
        ),
        "scenario_token": [f"token_{i}" for i in range(BATCH)],
    }


def build_decoder(config, seed: int = 0) -> TrajectoryDecoder:
    torch.manual_seed(seed)
    return TrajectoryDecoder(config)


def check_eval_path_unchanged(stage2_config, stage4_config) -> None:
    print("=" * 78)
    print("CHECK 1  the eval path is untouched, so step 0 reproduces stage2")
    print("=" * 78)
    generator = torch.Generator().manual_seed(0)
    inputs = decoder_inputs(stage4_config, generator)

    # Same seed for both, so the weights are identical and any difference is the code path.
    stage2 = build_decoder(stage2_config).eval()
    stage4 = build_decoder(stage4_config).eval()
    with torch.no_grad():
        out2 = stage2(**inputs)["proposals"]
        out4 = stage4(**inputs)["proposals"]

    identical = bool(torch.equal(out2, out4))
    print(f"  rwr_enabled in the stage4 config: {bool(stage4_config.rwr_enabled)}")
    print(f"  eval proposals bit-identical to stage2: {identical}")
    print(f"  max |difference|: {(out2 - out4).abs().max().item():.3e}")
    assert identical, "rwr changed the eval path; a stage4 checkpoint would not reproduce 94.85"


def check_reward_alignment(stage4_config) -> None:
    print()
    print("=" * 78)
    print("CHECK 2  the group is one anchor's G draws, they differ, and draw 0 is deployment")
    print("=" * 78)
    generator = torch.Generator().manual_seed(1)
    inputs = decoder_inputs(stage4_config, generator)
    decoder = build_decoder(stage4_config).train()
    group_size = int(stage4_config.rwr_group_size)

    output = decoder(**inputs)
    proposals = output["proposals"]
    group = output["rwr_group_proposals"]
    aux = output["diffusion_aux_list"][0]
    per_mode_mse = aux["rwr_per_mode_mse"]

    # What the deployment sampler produces for the same inputs. Draw 0 has to be this, because it
    # is the set the frozen scorer selects from and the set `train/score` reports.
    decoder.eval()
    with torch.no_grad():
        deployed = decoder(**inputs)["proposals"]

    # Spread within one anchor's group. Zero here means the reward has nothing to rank and the
    # objective is a fixed point, which is run 1's failure.
    within_anchor = (group[:, 1:] - group[:, :1]).abs().mean().item()
    across_modes = (group[:, 0, 1:] - group[:, 0, :1]).abs().mean().item()

    print(f"  group shape {tuple(group.shape)}, per-mode mse {tuple(per_mode_mse.shape)}")
    print(f"  G = {group_size} (must be >= 2)")
    print(f"  draw 0 equals the eval-mode sampler output: {bool(torch.equal(proposals, deployed))}")
    print(f"  proposals are draw 0: {bool(torch.equal(proposals, group[:, 0]))}")
    print(f"  mean |draw g - draw 0| within an anchor: {within_anchor:.4f}")
    print(f"  mean |mode m - mode 0| for reference:    {across_modes:.4f}")
    print(f"  proposals carry a gradient: {proposals.requires_grad}")
    print(f"  per-mode mse carries a gradient: {per_mode_mse.requires_grad}")
    print(f"  GT-target aux keys present: {sorted(set(aux) - {'rwr_per_mode_mse'})}")

    assert group_size >= 2, "with one draw per anchor there is nothing to rank"
    assert per_mode_mse.shape == (group.shape[0], group_size, group.shape[2])
    assert torch.equal(proposals, group[:, 0])
    assert torch.equal(proposals, deployed), "draw 0 is not the distribution deployment sees"
    assert within_anchor > 0.0, "the G draws are identical; the advantage is identically zero"
    assert not proposals.requires_grad, "proposals should be a no-grad sample"
    assert per_mode_mse.requires_grad, "the learning signal has no gradient"
    # The GT branch must not also run: its target is the human trajectory, which is the thing
    # this stage exists to stop imitating.
    assert "pred_delta_normed" not in aux


def check_weights(stage4_config, agent_config) -> None:
    print()
    print("=" * 78)
    print("CHECK 3  reward alignment through the reshape, then the weights")
    print("=" * 78)
    loss_kwargs = OmegaConf.to_container(agent_config.loss, resolve=True)
    num_modes = stage4_config.proposal_num
    group_size = int(stage4_config.rwr_group_size)
    generator = torch.Generator().manual_seed(2)
    hard = ChainFlowVLALoss(**{**loss_kwargs, "rwr_beta": 0.0})

    group = torch.randn(
        BATCH, group_size, num_modes, stage4_config.num_poses, 3, generator=generator
    )

    # A reward that is a deterministic function of the sample's own geometry, so a transpose
    # anywhere between the simulator call and the loss shows up as a mismatch. The simulator is
    # called once on the flattened `[batch, G * modes]` set; this is the only thing that keeps
    # each score attached to the sample that earned it. Packed the way the real scorer packs it --
    # seven channels with `final` last -- so `final_scores` is a strided slice here too.
    def geometric_reward(_targets, proposals, test=False):
        reward = proposals[..., 0].mean(dim=-1)
        target_scores = torch.stack([reward] * 7, dim=-1)
        final_scores = target_scores[..., -1]
        return final_scores, final_scores.amax(dim=1), target_scores, None, None, None

    scoring = hard._invoke_scoring(geometric_reward, {}, group.flatten(1, 2))
    scoring = hard._split_group_scoring(scoring, group_size, num_modes)
    group_scores = scoring["rwr_group_scores"]
    expected = group[..., 0].mean(dim=-1)
    aligned = bool(torch.allclose(group_scores, expected))
    deployed_scores_match = bool(torch.equal(scoring["final_scores"], group_scores[:, 0]))
    sub_metrics_sliced = tuple(scoring["target_scores"].shape) == (BATCH, num_modes, 7)
    print(f"  each score sits on the sample that earned it: {aligned}")
    print(f"  final_scores is the deployed draw: {deployed_scores_match}")
    print(f"  sub-metrics sliced back to the deployed draw: {sub_metrics_sliced}")
    assert aligned, "the reward is misaligned with the samples; the objective trains noise"
    assert deployed_scores_match
    assert sub_metrics_sliced

    # Now the weights. Mode `winner` has a better draw at g=1; every other mode's draws tie, so
    # those modes have nothing to learn and must contribute exactly zero.
    winner = 7
    reward = torch.full((BATCH, group_size, num_modes), 0.80)
    reward[:, 1, winner] = 0.99
    per_mode_mse = torch.rand(
        BATCH, group_size, num_modes, generator=generator
    ).requires_grad_(True)
    pred = {
        "diffusion_aux_list": [{"rwr_per_mode_mse": per_mode_mse}],
        "proposals": group[:, 0],
    }
    scoring = {"final_scores": reward[:, 0], "rwr_group_scores": reward}

    out = hard._rwr_loss_bundle(pred, scoring, torch.zeros(()))
    out["rwr_loss"].backward()
    weights = per_mode_mse.grad * BATCH  # d/dmse of a batch mean is weights / BATCH

    tied_weight = weights.sum(dim=1)[:, torch.arange(num_modes) != winner].abs().max().item()
    print(f"  min weight: {weights.min().item():.3e}  (must be >= 0)")
    print(f"  per-scene weight sum: {weights.sum(dim=(1, 2)).tolist()}")
    print(f"  largest weight on a mode whose G draws tie: {tied_weight:.3e}  (must be 0)")
    print(f"  weight on the rewarded draw g=1 of mode {winner}: "
          f"{weights[:, 1, winner].mean().item():.4f}")
    print(f"  weight on the unrewarded draw g=0 of mode {winner}: "
          f"{weights[:, 0, winner].mean().item():.4f}")
    print(f"  effective modes: {out['rwr_effective_modes'].item():.3f}")
    print(f"  group gain (best of G over the deployed draw): {out['rwr_group_gain'].item():.4f}")
    print(f"  improve frac: {out['rwr_improve_frac'].item():.4f}")
    assert weights.min() >= 0.0, "a negative weight maximises the denoising MSE and diverges"
    assert torch.allclose(weights.sum(dim=(1, 2)), torch.ones(BATCH), atol=1e-6)
    assert tied_weight == 0.0, "a mode with nothing to win is still being pulled"
    assert weights[:, 0, winner].abs().max() == 0.0, "beta=0 must target only the best draw"
    assert out["rwr_effective_modes"].item() < 1.5  # one mode has an advantage, so ~1
    assert abs(out["rwr_group_gain"].item() - 0.19 / num_modes) < 1e-4
    assert abs(out["rwr_improve_frac"].item() - 1.0 / num_modes) < 1e-6

    # A larger temperature has to spread the weights over the group, or the knob is not a knob.
    per_mode_mse.grad = None
    soft = ChainFlowVLALoss(**{**loss_kwargs, "rwr_beta": 0.5})
    soft_out = soft._rwr_loss_bundle(pred, scoring, torch.zeros(()))
    soft_out["rwr_loss"].backward()
    soft_weights = per_mode_mse.grad * BATCH
    print(f"  weight on g=0 of mode {winner} at beta=0.5: "
          f"{soft_weights[:, 0, winner].mean().item():.4f}")
    assert soft_weights.min() >= 0.0
    assert soft_weights[:, 0, winner].min() > 0.0, "rwr_beta does not soften the group choice"

    # Every draw of every mode tied: nothing to improve anywhere, so the term must vanish
    # entirely rather than regress each mode onto its own output -- that fixed point is run 1.
    flat = {"final_scores": reward[:, 0], "rwr_group_scores": torch.full_like(reward, 0.9)}
    flat_out = hard._rwr_loss_bundle(pred, flat, torch.zeros(()))
    print(f"  loss when every draw ties: {flat_out['rwr_loss'].item():.3e}  (must be 0)")
    assert flat_out["rwr_loss"].item() == 0.0

    # The selection weighting. The deployed number is the score of the one proposal the frozen
    # scorer selects, so a mode the scorer ranks outside its top-k must not receive gradient no
    # matter how much its own group says it could improve. Two modes with an identical advantage,
    # one inside the scorer's window and one outside it: the objective has to follow the scorer.
    topk = int(loss_kwargs["rwr_select_topk"])
    inside, outside = 7, 23
    two = torch.full((BATCH, group_size, num_modes), 0.80)
    two[:, 1, inside] = 0.99
    two[:, 1, outside] = 0.99
    # Rank the modes so that `inside` is the scorer's top pick and `outside` is last. The gaps are
    # deliberately at the 0.001 scale the real scorer shows, to prove the cutoff is a rank and not
    # a threshold.
    pdm_score = torch.zeros(BATCH, num_modes)
    pdm_score[:, :] = -0.001 * torch.arange(num_modes).float()
    pdm_score[:, inside] = 0.0
    pdm_score[:, 0] = -0.0005
    pdm_score[:, outside] = -1.0

    def select_case(mix: float):
        module = ChainFlowVLALoss(**{**loss_kwargs, "rwr_beta": 0.0, "rwr_select_mix": mix})
        per_mode_mse.grad = None
        graded = {"final_scores": two[:, 0], "rwr_group_scores": two}
        bundle = module._rwr_loss_bundle(
            {**pred, "pdm_score": pdm_score}, graded, torch.zeros(())
        )
        bundle["rwr_loss"].backward()
        return bundle, per_mode_mse.grad * BATCH

    on, on_w = select_case(1.0)
    off, off_w = select_case(0.0)
    w_in = on_w[:, 1, inside].mean().item()
    w_out = on_w[:, 1, outside].mean().item()
    print(f"  two modes tie on advantage; the scorer ranks {inside} first and {outside} last")
    print(f"  weight inside the scorer's top-{topk}:  {w_in:.4f}")
    print(f"  weight outside it: {w_out:.3e}  (must be 0)")
    print(f"  select_eff_modes, weighting on:  {on['rwr_select_eff_modes'].item():.3f}"
          f"  (topk is {topk})")
    print(f"  select_eff_modes, weighting off: {off['rwr_select_eff_modes'].item():.3f}"
          f"  (uniform is {num_modes})")
    print(f"  mix=0 splits the two modes evenly: "
          f"{off_w[:, 1, inside].mean().item():.4f} / {off_w[:, 1, outside].mean().item():.4f}")
    assert on_w.min() >= 0.0
    assert torch.allclose(on_w.sum(dim=(1, 2)), torch.ones(BATCH), atol=1e-6)
    assert w_out == 0.0, "a mode the scorer will never deploy is still being trained"
    assert abs(w_in - 1.0) < 1e-6, "the whole weight must land on the one deployable advantaged mode"
    # The advantage gate still has to veto: a mode whose draws tie gets nothing even though it is
    # inside the scorer's window, or the term starts pulling modes already at their ceiling.
    keep = torch.ones(num_modes, dtype=torch.bool)
    keep[inside] = keep[outside] = False
    assert on_w.sum(dim=1)[:, keep].abs().max() == 0.0, \
        "selection weighting overrode the advantage gate"
    assert abs(on["rwr_select_eff_modes"].item() - topk) < 1e-3, \
        "the selection weight is not uniform over the scorer's top-k"
    assert abs(off["rwr_select_eff_modes"].item() - num_modes) < 1e-3, \
        "rwr_select_mix=0 must fall back to a uniform selection weight"
    assert torch.allclose(off_w[:, 1, inside], off_w[:, 1, outside], atol=1e-6), \
        "rwr_select_mix=0 does not recover the pure-advantage weighting"

    # safe_frac stayed as a diagnostic after gating on it lost 0.17 of val/score. It still has to
    # report the corridor width, because it is what marks the scenes that break.
    def safe_frac_case(perfect_modes: int):
        target_scores = torch.zeros(BATCH, num_modes, 7)
        target_scores[:, :perfect_modes, :] = 1.0
        graded = {
            "final_scores": reward[:, 0],
            "rwr_group_scores": reward,
            "target_scores": target_scores,
        }
        per_mode_mse.grad = None
        bundle = hard._rwr_loss_bundle(pred, graded, torch.zeros(()))
        bundle["rwr_loss"].backward()
        return bundle, per_mode_mse.grad * BATCH

    wide, wide_w = safe_frac_case(num_modes)
    narrow, _ = safe_frac_case(0)
    print(f"  safe_frac, every proposal safe: {wide['rwr_safe_frac'].item():.3f}")
    print(f"  safe_frac, no proposal safe:    {narrow['rwr_safe_frac'].item():.3f}")
    assert abs(wide["rwr_safe_frac"].item() - 1.0) < 1e-6
    assert narrow["rwr_safe_frac"].item() == 0.0
    # And it must stay a readout: knowing the corridor width cannot change a single weight.
    assert torch.allclose(wide_w, weights, atol=1e-6), "safe_frac is still steering the objective"

    # The collapse readout has to actually read collapse.
    collapsed = dict(pred)
    collapsed["proposals"] = pred["proposals"][:, :1].expand_as(pred["proposals"]).contiguous()
    collapsed_out = hard._rwr_loss_bundle(collapsed, scoring, torch.zeros(()))
    print(f"  min pairwise L1, distinct proposals: {out['rwr_min_pairwise_l1'].item():.4f}")
    print(f"  min pairwise L1, identical proposals: {collapsed_out['rwr_min_pairwise_l1'].item():.4f}")
    assert collapsed_out["rwr_min_pairwise_l1"].item() < out["rwr_min_pairwise_l1"].item()


def check_frozen_parameters(agent_config) -> None:
    print()
    print("=" * 78)
    print("CHECK 4  only the diffusion decoder trains; the AR anchors are frozen")
    print("=" * 78)
    model = ChainFlowVLAModel(sensorless(agent_config.config))
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    total = sum(p.numel() for p in model.parameters())
    trainable_numel = sum(p.numel() for p in model.parameters() if p.requires_grad)
    prefix = "trajectory_decoder.diffusion_decoder"

    print(f"  trainable params: {trainable_numel} / {total} "
          f"({100 * trainable_numel / total:.2f}%)")
    print(f"  trainable tensors outside {prefix}: "
          f"{[n for n in trainable if not n.startswith(prefix)]}")
    assert trainable, "nothing is trainable"
    assert all(name.startswith(prefix) for name in trainable)
    # The AR decoders produce the anchors each mode is conditioned on. If they move, the modes
    # stop being distinguishable and the anti-collapse argument goes with them.
    assert not any(
        p.requires_grad for n, p in model.named_parameters() if "ar_decoders" in n
    )
    print("  ar_decoders frozen: True")


def check_optimisation_is_selective(stage4_config, agent_config) -> None:
    print()
    print("=" * 78)
    print("CHECK 5  optimising moves the rewarded mode towards the rewarded draw")
    print("=" * 78)
    loss_kwargs = OmegaConf.to_container(agent_config.loss, resolve=True)
    loss_module = ChainFlowVLALoss(**{**loss_kwargs, "rwr_beta": 0.0})
    generator = torch.Generator().manual_seed(3)
    inputs = decoder_inputs(stage4_config, generator)
    decoder = build_decoder(stage4_config).train()
    num_modes = stage4_config.proposal_num
    group_size = int(stage4_config.rwr_group_size)

    # A fixed reward that names one draw of one mode, held constant across steps so that any
    # change in the per-mode MSE is attributable to the objective rather than to a moving target.
    # Every other mode's draws tie, so they must not move.
    winner_mode, winner_draw = 7, 1
    reward = torch.full((BATCH, group_size, num_modes), 0.80)
    reward[:, winner_draw, winner_mode] = 0.99
    scoring = {"final_scores": reward[:, 0], "rwr_group_scores": reward}

    optimizer = torch.optim.Adam(
        [p for p in decoder.diffusion_decoder.parameters() if p.requires_grad], lr=1e-3
    )

    def measure() -> Tuple[torch.Tensor, float]:
        torch.manual_seed(11)  # same timestep and noise draw every time, so this is comparable
        output = decoder(**inputs)
        bundle = loss_module._rwr_loss_bundle(output, scoring, torch.zeros(()))
        aux = output["diffusion_aux_list"][0]
        return aux["rwr_per_mode_mse"].detach().clone(), bundle["rwr_min_pairwise_l1"].item()

    before, spread_before = measure()
    for _ in range(30):
        torch.manual_seed(11)
        output = decoder(**inputs)
        loss = loss_module._rwr_loss_bundle(output, scoring, torch.zeros(()))["rwr_loss"]
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    after, spread_after = measure()

    delta = (after - before).mean(dim=0)
    rewarded = delta[winner_draw, winner_mode]
    other_modes = torch.cat(
        [delta[winner_draw, :winner_mode], delta[winner_draw, winner_mode + 1:]]
    )
    print(f"  mse change at the rewarded draw {winner_draw} of mode {winner_mode}: "
          f"{rewarded.item():+.5f}")
    print(f"  mse change at the unrewarded draw of the same mode: "
          f"{delta[1 - winner_draw, winner_mode].item():+.5f}")
    print(f"  mean mse change at the other {num_modes - 1} modes: "
          f"{other_modes.mean().item():+.5f}")
    print(f"  min pairwise L1 among the deployed proposals: "
          f"{spread_before:.4f} -> {spread_after:.4f}")
    assert rewarded < 0.0, "the rewarded draw did not improve; the objective does nothing"
    assert rewarded < other_modes.mean(), "the loss is not selective across modes"
    assert rewarded < delta[1 - winner_draw, winner_mode], "the loss is not selective across draws"


def check_module_modes(agent_config) -> None:
    print()
    print("=" * 78)
    print("CHECK 6  as constructed: AR path in eval, diffusion decoder in train")
    print("=" * 78)
    # Lightning >= 2.2 does not call LightningModule.train() at the start of fit, so whatever
    # mode the model is built in is the mode it trains in. This is the check that the frozen AR
    # dropout is off: with it live the anchors move by ~0.05 m and the reward would be earned on
    # a distribution deployment never produces.
    model = ChainFlowVLAModel(sensorless(agent_config.config))
    decoder = model.trajectory_decoder
    print(f"  model.training (flag that keeps train/score observable): {model.training}")
    print(f"  trajectory_transformer.training: {decoder.trajectory_transformer.training}")
    print(f"  ar_decoders[0].training: {decoder.ar_decoders[0].training}")
    print(f"  diffusion_decoder.training: {decoder.diffusion_decoder.training}")
    print(f"  score_decoder.training: {model.score_decoder.training}")
    assert model.training
    assert decoder.diffusion_decoder.training
    assert not decoder.trajectory_transformer.training
    assert not any(m.training for m in decoder.ar_decoders)
    assert not model.score_decoder.training
    active_dropout = [
        name
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Dropout) and module.training and module.p > 0.0
        and not name.startswith("trajectory_decoder.diffusion_decoder")
    ]
    print(f"  active dropout outside the diffusion decoder: {active_dropout}")
    assert not active_dropout

    # And the invariant survives the eval/train toggle Lightning does around each val loop.
    model.eval()
    assert not decoder.diffusion_decoder.training and not model.training
    model.train()
    assert decoder.diffusion_decoder.training and not decoder.trajectory_transformer.training
    print("  invariant survives the eval/train toggle around validation: True")


def check_amp_gradient_coverage(stage4_config, agent_config) -> None:
    print()
    print("=" * 78)
    print("CHECK 7  under AMP every trainable tensor still receives a gradient")
    print("=" * 78)
    # This stage runs the sampler under no_grad and then a training pass, both inside the one
    # autocast region Lightning opens per step. Autocast caches the fp16 copy it makes of every
    # nn.Linear weight; the copies made during sampling carry no grad_fn, and the training pass
    # reuses them, so the gradient never reaches the fp32 parameter. It is silent -- the loss is
    # a healthy non-zero number and only norm/embedding tensors (not on autocast's cast list)
    # keep training. Runs 1 and 2 both trained 51 of 265 tensors this way, which is also what DDP
    # was reporting as unused parameters. The signature is `grad is None`, not a small gradient,
    # so that is what is asserted; magnitudes are meaningless on a fresh init whose output
    # projection is zero-initialised.
    loss_kwargs = OmegaConf.to_container(agent_config.loss, resolve=True)
    loss_module = ChainFlowVLALoss(**loss_kwargs)
    generator = torch.Generator().manual_seed(5)
    inputs = decoder_inputs(stage4_config, generator)
    decoder = build_decoder(stage4_config).train()
    group_size = int(stage4_config.rwr_group_size)
    reward = torch.rand(
        BATCH, group_size, stage4_config.proposal_num, generator=generator
    ) * 0.2 + 0.8
    scoring = {"final_scores": reward[:, 0], "rwr_group_scores": reward}

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, cache_enabled=True):
        output = decoder(**inputs)
        loss = loss_module._rwr_loss_bundle(output, scoring, torch.zeros(()))["rwr_loss"]
    loss.backward()

    params = list(decoder.diffusion_decoder.named_parameters())
    disconnected = [name for name, p in params if p.requires_grad and p.grad is None]
    print(f"  rwr_loss under autocast: {loss.item():.4f}")
    print(f"  trainable tensors: {len(params)}, disconnected: {len(disconnected)}")
    if disconnected:
        print(f"  first disconnected: {disconnected[:6]}")
    assert not disconnected, (
        f"{len(disconnected)} of {len(params)} diffusion-decoder tensors get no gradient under "
        "autocast; the no_grad sampler poisoned the autocast weight cache"
    )


def main() -> None:
    stage4_agent = load_config("chainflow_vla_stage4_rwr")
    stage2_agent = load_config("chainflow_vla_stage2")
    stage4_config = stage4_agent.config
    stage2_config = stage2_agent.config

    check_eval_path_unchanged(stage2_config, stage4_config)
    check_reward_alignment(stage4_config)
    check_weights(stage4_config, stage4_agent)
    check_frozen_parameters(stage4_agent)
    check_optimisation_is_selective(stage4_config, stage4_agent)
    check_module_modes(stage4_agent)
    check_amp_gradient_coverage(stage4_config, stage4_agent)

    print()
    print("=" * 78)
    print("all checks passed -- the plumbing is right, which is not the same as the objective")
    print("working. Judge that on train/best_score, train/rwr_mean_score and navtest.")
    print("=" * 78)


if __name__ == "__main__":
    main()
