"""
Wiring check for the stage4 reward-weighted-regression stage. CPU only, no data, no
checkpoint, seconds.

Stage 4 replaces the diffusion decoder's training target: instead of denoising towards the
human trajectory it denoises towards its own samples, weighted by the simulator reward each
one earns. Six things are worth verifying mechanically because getting any of them wrong is
silent, and three of them were silent failures in the selector stage before:

1. The eval path is untouched, so an untrained stage4 checkpoint reproduces stage2 exactly.
   That is the rollback guarantee: the score cannot start below 94.85.
2. The reward and the loss are aligned by mode index. The reward is computed on
   ``pred["proposals"]``, so those must be the *sampled* proposals the per-mode MSE was built
   from, produced by the 12-step deployment sampler in eval mode -- not the train branch's
   one-step reconstruction of a GT-noised sample. Getting this wrong trains the decoder to
   improve a distribution it never sees at deployment, which is exactly how the selector
   stage's first run wasted four epochs.
3. The reward weights are non-negative and normalised, and at beta=0 the gradient lands only
   on the best-rewarded mode. Non-negativity is not cosmetic: a signed advantage would ask the
   network to *maximise* the denoising MSE on below-average samples, which is unbounded.
4. Only the diffusion decoder is trainable, and the AR anchors in particular are frozen --
   they are what keeps the 64 outputs distinct.
5. Optimising the objective reinforces the rewarded mode specifically, and the collapse
   readout responds. If the loss fell equally on every mode this would be self-distillation
   with no policy improvement in it.
6. The model is *constructed* in the right mode, because Lightning >= 2.2 does not call
   LightningModule.train() at the start of fit. Dropout left live in the frozen AR path moves
   the anchors by ~0.05 m, which is (2) again by a different route.

Passing this means the plumbing is right, not that the objective works. There is no held-out
set here and the reward is synthetic, so it cannot see a generalisation failure -- the
selector stage's check passed while three objectives lost PDMS on navtest.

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


def check_reward_alignment(stage4_config) -> Tuple[TrajectoryDecoder, Dict[str, torch.Tensor]]:
    print()
    print("=" * 78)
    print("CHECK 2  the reward and the loss are aligned by mode index")
    print("=" * 78)
    generator = torch.Generator().manual_seed(1)
    inputs = decoder_inputs(stage4_config, generator)
    decoder = build_decoder(stage4_config).train()

    output = decoder(**inputs)
    proposals = output["proposals"]
    aux = output["diffusion_aux_list"][0]
    per_mode_mse = aux["rwr_per_mode_mse"]

    # What the deployment sampler produces for the same inputs. `proposals` has to be this,
    # because that is the tensor the simulator reward will be computed on.
    decoder.eval()
    with torch.no_grad():
        deployed = decoder(**inputs)["proposals"]

    matches_deployed = bool(torch.equal(proposals, deployed))
    print(f"  proposals shape {tuple(proposals.shape)}, per-mode mse {tuple(per_mode_mse.shape)}")
    print(f"  train-mode proposals equal the eval-mode sampler output: {matches_deployed}")
    print(f"  proposals carry a gradient: {proposals.requires_grad}")
    print(f"  per-mode mse carries a gradient: {per_mode_mse.requires_grad}")
    print(f"  GT-target aux keys present: {sorted(set(aux) - {'rwr_per_mode_mse'})}")

    assert per_mode_mse.shape == proposals.shape[:2]
    assert matches_deployed, "the reward would be computed on a different distribution than the loss"
    assert not proposals.requires_grad, "proposals should be a no-grad sample"
    assert per_mode_mse.requires_grad, "the learning signal has no gradient"
    # The GT branch must not also run: its target is the human trajectory, which is the thing
    # this stage exists to stop imitating.
    assert "pred_delta_normed" not in aux
    return decoder, inputs


def check_weights(stage4_config, agent_config) -> None:
    print()
    print("=" * 78)
    print("CHECK 3  reward weights: non-negative, normalised, selective at beta=0")
    print("=" * 78)
    loss_kwargs = OmegaConf.to_container(agent_config.loss, resolve=True)
    num_modes = stage4_config.proposal_num
    generator = torch.Generator().manual_seed(2)

    # The reward's tie structure matters: on navtest ~22.6 of 64 proposals sit within 1e-3 of
    # the oracle while the mean of 64 is 0.824, so a flat uniform draw is not representative.
    reward = 0.5 + 0.45 * torch.rand(BATCH, num_modes, generator=generator)
    reward[:, 0] = 0.999
    per_mode_mse = torch.rand(BATCH, num_modes, generator=generator).requires_grad_(True)
    pred = {
        "diffusion_aux_list": [{"rwr_per_mode_mse": per_mode_mse}],
        "proposals": torch.randn(BATCH, num_modes, stage4_config.num_poses, 3, generator=generator),
    }
    scoring = {"final_scores": reward, "best_scores": reward.amax(dim=1)}

    hard = ChainFlowVLALoss(**{**loss_kwargs, "rwr_beta": 0.0})
    out = hard._rwr_loss_bundle(pred, scoring, torch.zeros(()))
    out["rwr_loss"].backward()
    weights = per_mode_mse.grad * BATCH  # d/dmse of a batch mean is weights / BATCH

    print(f"  min weight: {weights.min().item():.3e}  (must be >= 0)")
    print(f"  per-scene weight sum: {weights.sum(dim=1).tolist()}")
    print(f"  effective modes at beta=0: {out['rwr_effective_modes'].item():.3f}")
    print(f"  gradient concentrated on the reward argmax: "
          f"{bool(torch.equal(weights.argmax(dim=1), reward.argmax(dim=1)))}")
    assert weights.min() >= 0.0, "a negative weight maximises the denoising MSE and diverges"
    assert torch.allclose(weights.sum(dim=1), torch.ones(BATCH), atol=1e-6)
    assert torch.equal(weights.argmax(dim=1), reward.argmax(dim=1))
    assert out["rwr_effective_modes"].item() < 1.5

    # A larger temperature has to spread the weights, or the knob is not a knob.
    per_mode_mse.grad = None
    soft = ChainFlowVLALoss(**{**loss_kwargs, "rwr_beta": 0.05})
    soft_out = soft._rwr_loss_bundle(pred, scoring, torch.zeros(()))
    soft_out["rwr_loss"].backward()
    soft_weights = per_mode_mse.grad * BATCH
    print(f"  effective modes at beta=0.05: {soft_out['rwr_effective_modes'].item():.3f}")
    assert soft_weights.min() >= 0.0
    assert soft_out["rwr_effective_modes"].item() > out["rwr_effective_modes"].item()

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
    print("CHECK 5  optimising the objective reinforces the rewarded mode specifically")
    print("=" * 78)
    loss_kwargs = OmegaConf.to_container(agent_config.loss, resolve=True)
    loss_module = ChainFlowVLALoss(**{**loss_kwargs, "rwr_beta": 0.0})
    generator = torch.Generator().manual_seed(3)
    inputs = decoder_inputs(stage4_config, generator)
    decoder = build_decoder(stage4_config).train()
    num_modes = stage4_config.proposal_num

    # A fixed reward that names one mode, held constant across steps so that any change in the
    # per-mode MSE is attributable to the objective rather than to a moving target.
    reward = torch.full((BATCH, num_modes), 0.80)
    winner = 7
    reward[:, winner] = 0.99
    scoring = {"final_scores": reward, "best_scores": reward.amax(dim=1)}

    optimizer = torch.optim.Adam(
        [p for p in decoder.diffusion_decoder.parameters() if p.requires_grad], lr=1e-3
    )

    def measure() -> Tuple[torch.Tensor, float]:
        torch.manual_seed(11)  # same timestep and noise draw every time, so this is comparable
        output = decoder(**inputs)
        aux = output["diffusion_aux_list"][0]
        bundle = loss_module._rwr_loss_bundle(
            {**output, **{"proposals": output["proposals"]}}, scoring, torch.zeros(())
        )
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
    others = torch.cat([delta[:winner], delta[winner + 1:]])
    print(f"  mse change at the rewarded mode {winner}: {delta[winner].item():+.5f}")
    print(f"  mean mse change at the other {num_modes - 1} modes: {others.mean().item():+.5f}")
    print(f"  min pairwise L1 among proposals: {spread_before:.4f} -> {spread_after:.4f}")
    assert delta[winner] < 0.0, "the rewarded mode did not improve; the objective does nothing"
    assert delta[winner] < others.mean(), "the loss is not selective; this is plain self-distillation"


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

    print()
    print("=" * 78)
    print("all checks passed -- the plumbing is right, which is not the same as the objective")
    print("working. Judge that on train/best_score, train/rwr_mean_score and navtest.")
    print("=" * 78)


if __name__ == "__main__":
    main()
