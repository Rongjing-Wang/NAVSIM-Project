"""
Stage 3 GRPO forward + loss unit tests. CPU only, no checkpoint, no metric cache, no backbone.

tools/test_grpo_sampler.py already proves the sampler and the per-step log-prob. This file proves
the wiring on top of them, which is where the bugs that a passing training run cannot show you live:

1. ``_forward_train_grpo`` folds K draws into one mode axis and unfolds them back correctly, i.e.
   ``grpo_group_proposals[b, k, m]`` really is draw k of mode m and not a transposed view of it.
2. The frozen reference decoder is invisible to ``parameters()``, ``state_dict()`` and
   ``named_modules()``. If it were registered it would be optimized, checkpointed, and scanned by
   DDP -- and its never-used grads would stall the allreduce.
3. ``_attach_grpo_selection``'s gathers agree with a plain Python loop, and the chain it keeps
   decodes back to the trajectory it says it selected. A silent transpose here would train on a
   trajectory that no draw ever deployed while every logged number stayed plausible.
4. ``_grpo_loss_bundle``: the advantage is group-centred, degenerate groups contribute exactly zero
   gradient, and the gradient sign is right -- an above-average draw's log-prob must go up.

  python tools/test_grpo_forward.py
"""

from __future__ import annotations

import sys

import torch


class _Config:
    """Minimal stand-in for the hydra agent config, ddim + grpo branch only."""

    diffusion_type = "ddim"
    diffusion_num_inference_steps = 5
    ddim_num_train_timesteps = 1000
    ddim_beta_schedule = "scaled_linear"
    tf_d_model = 32
    tf_d_ffn = 64
    tf_dropout = 0.0
    diffusion_num_layers = 2
    diffusion_num_heads = 4
    diffusion_vlm_hidden_dim = 16
    diffusion_ego_status_dim = 5
    num_poses = 4
    proposal_num = 6
    diffusion_eval_noise_seed = 27
    ddim_sampling_eta = 1.0
    ttc = 5.0
    comfort = 2.0
    train_scorer = True
    grpo = {
        "enabled": True,
        "group_size": 4,
        "bc_coef": 0.1,
        "bc_num_modes": 3,
        "min_logprob_denoising_std": 0.1,
        "reward_progress_weight": 10.0,
        "advantage_eps": 1.0e-4,
        "drop_degenerate_groups": True,
        "gamma_denoising": 0.6,
        "logprob_clamp": [-20.0, 5.0],
    }


BATCH = 2
GROUP = _Config.grpo["group_size"]
MODES = _Config.proposal_num
POSES = _Config.num_poses
STEPS = _Config.diffusion_num_inference_steps


def _build():
    from navsim.agents.chainflow_vla.decoders.decoder_traj.dit import DiffusionTrajectoryDecoder

    torch.manual_seed(0)
    # train mode on purpose: the GRPO branch only exists there, and train mode is also what makes
    # `_sample_initial_noise` return unseeded noise, so the K draws are i.i.d.
    decoder = DiffusionTrajectoryDecoder(_Config()).train()
    proposals = torch.randn(BATCH, MODES, POSES, 3)
    vlm = torch.randn(BATCH, 5, _Config.diffusion_vlm_hidden_dim)
    ego_status_last = torch.randn(BATCH, 8)
    return decoder, proposals, vlm, ego_status_last, ["tok_a", "tok_b"]


def test_rollout_shapes(decoder, proposals, vlm, ego_status_last, tokens):
    ego = ego_status_last[..., 3:]
    out = decoder(
        {
            "ar_proposals": proposals,
            "vlm_hidden_state": vlm,
            "ego_status_feature": ego,
            "scenario_token": tokens,
        }
    )
    assert out["grpo_group_proposals"].shape == (BATCH, GROUP, MODES, POSES, 3)
    assert out["grpo_chain"].shape == (BATCH, STEPS + 1, GROUP, MODES, POSES, 3)
    assert out["grpo_timesteps"].shape == (STEPS,)
    assert torch.equal(out["proposals"], out["grpo_group_proposals"][:, 0])
    assert not out["grpo_chain"].requires_grad

    # The unfold has to be the exact inverse of the fold. Decoding the kept chain's x_0 against the
    # anchor of mode m must reproduce that (draw, mode) proposal; a transposed reshape would still
    # give the right *shape* and quietly pair draw k's chain with mode m's anchor.
    decoded = decoder._decode_sample(
        out["grpo_anchors"][:, None].expand(-1, GROUP, -1, -1, -1).reshape(
            BATCH, GROUP * MODES, POSES, 3
        ),
        out["grpo_chain"][:, -1].reshape(BATCH, GROUP * MODES, POSES, 3),
    ).reshape(BATCH, GROUP, MODES, POSES, 3)
    assert torch.equal(decoded, out["grpo_group_proposals"]), \
        f"max|delta| = {(decoded - out['grpo_group_proposals']).abs().max():.3e}"

    # K i.i.d. draws of the same conditioning must actually differ, or the group has no variance and
    # every advantage is identically zero.
    spread = (out["grpo_group_proposals"] - out["grpo_group_proposals"].mean(dim=1, keepdim=True))
    assert float(spread.abs().max()) > 0.0, "the K draws are identical"
    print(f"  [1] rollout {tuple(out['grpo_group_proposals'].shape)}, chain "
          f"{tuple(out['grpo_chain'].shape)}, fold/unfold exact, draw spread "
          f"{float(spread.abs().mean()):.3e}")
    return out


def test_reference_is_unregistered(decoder, proposals, vlm, ego_status_last, tokens):
    before_params = {n for n, _ in decoder.named_parameters()}
    before_state = set(decoder.state_dict())
    before_modules = {n for n, _ in decoder.named_modules()}

    reference = decoder._reference_decoder()
    assert decoder._reference_decoder() is reference, "reference must be built once, not per step"
    assert not any(p.requires_grad for p in reference.parameters())
    assert {n for n, _ in decoder.named_parameters()} == before_params
    assert set(decoder.state_dict()) == before_state
    assert {n for n, _ in decoder.named_modules()} == before_modules

    # It must be a snapshot, not an alias: stepping the live decoder must not move the teacher.
    with torch.no_grad():
        for param in decoder.parameters():
            param.add_(0.1)
    live = dict(decoder.named_parameters())
    moved = [n for n, p in reference.named_parameters() if not torch.equal(p, live[n])]
    assert moved, "reference is aliasing the live weights"
    print(f"  [2] reference frozen and unregistered ({len(before_params)} params unchanged, "
          f"{len(moved)} tensors now differ from the live policy)")


def test_bc_logprobs(decoder, proposals, vlm, ego_status_last, tokens):
    ego = ego_status_last[..., 3:]
    bc = decoder.grpo_bc_logprobs(proposals, vlm, ego, tokens)
    keep = _Config.grpo["bc_num_modes"]
    assert bc.shape == (BATCH, STEPS, keep), bc.shape
    assert bc.requires_grad, "the BC term is a gradient path, not a metric"

    # A random subset each step, so two calls must not agree.
    torch.manual_seed(7)
    first = decoder.grpo_bc_logprobs(proposals, vlm, ego, tokens)
    second = decoder.grpo_bc_logprobs(proposals, vlm, ego, tokens)
    assert not torch.equal(first, second), "the BC mode subset is not being resampled"
    print(f"  [3] grpo_bc_logprobs {tuple(bc.shape)} ({keep} of {MODES} modes), resampled per call")


def test_selection_gathers(decoder, proposals, vlm, ego_status_last, tokens, rollout):
    """The model's gathers must agree with a Python loop, on a scorer whose choice we control."""
    from navsim.agents.chainflow_vla.chainflow_vla_model import ChainFlowVLAModel

    class _Scorer:
        """Ranks modes by summed x, which differs per draw -- so K draws pick different modes."""

        @staticmethod
        def __call__(proposals, scene_features, ego_token, vlm_hidden_state):
            return {"pdm_score": proposals[..., 0].sum(dim=-1)}

    class _TrajShim:
        def __init__(self, inner):
            self.grpo_logprobs = inner.grpo_logprobs
            self.grpo_bc_logprobs = inner.grpo_bc_logprobs

    class _ModelShim:
        score_decoder = _Scorer()
        _grpo_bc_coef = 0.1

        def __init__(self, inner):
            self.trajectory_decoder = _TrajShim(inner)

    output = dict(rollout)
    encoded = {
        "scene_features": torch.zeros(BATCH, 1, _Config.tf_d_model),
        "ego_token": torch.zeros(BATCH, 1, _Config.tf_d_model),
        "ego_status_last": ego_status_last,
    }
    features = {"vlm_hidden_state": vlm, "scenario_token": tokens}
    ChainFlowVLAModel._attach_grpo_selection(_ModelShim(decoder), output, encoded, features)

    group_proposals = rollout["grpo_group_proposals"]
    logits = group_proposals[..., 0].sum(dim=-1)
    reference_traj = torch.stack(
        [
            torch.stack(
                [group_proposals[b, k, int(torch.argmax(logits[b, k]))] for k in range(GROUP)]
            )
            for b in range(BATCH)
        ]
    )
    assert torch.equal(output["grpo_selected_trajectory"], reference_traj)
    assert output["grpo_selected_idx"].shape == (BATCH, GROUP)
    assert output["grpo_group_logits"].shape == (BATCH, GROUP, MODES)
    assert output["grpo_logprobs"].shape == (BATCH, STEPS, GROUP)
    assert output["grpo_logprobs"].requires_grad
    assert output["grpo_bc_logprobs"].shape == (BATCH, STEPS, _Config.grpo["bc_num_modes"])
    for popped in ("grpo_chain", "grpo_anchors", "grpo_timesteps"):
        assert popped not in output, f"{popped} should be consumed by the selection"

    # The scorer's picks must not all collapse onto one mode, or this test proves nothing about the
    # per-draw gather.
    distinct = len({int(i) for i in output["grpo_selected_idx"].flatten()})
    assert distinct > 1, "every draw selected the same mode; the gather is untested"
    print(f"  [4] selection gathers match a Python loop, {distinct} distinct modes over "
          f"{BATCH * GROUP} draws, logprobs {tuple(output['grpo_logprobs'].shape)}")
    return output


def test_loss_bundle(decoder, output):
    """Advantage is group-centred, degenerate groups are inert, and the gradient sign is right."""
    from navsim.agents.chainflow_vla.losses.loss import PER_SAMPLE_LOSS_KEYS, ChainFlowVLALoss

    loss_module = ChainFlowVLALoss(grpo_weight=1.0)
    zero = torch.zeros(())

    # Channel order is [noc, dac, ego_progress, ttc, comfort, ddc, final]. Group 0 is degenerate --
    # all K draws identical -- and group 1 has spread, with draw 0 the worst and the last the best.
    scores = torch.zeros(BATCH, GROUP, 7)
    scores[..., 0] = 1.0
    scores[..., 1] = 1.0
    scores[..., 3] = 1.0
    scores[..., 4] = 1.0
    scores[0, :, 2] = 0.5
    scores[1, :, 2] = torch.linspace(0.2, 0.8, GROUP)
    scores[..., -1] = scores[..., 2]

    bundle = loss_module._grpo_loss_bundle(
        output, {"grpo_target_scores": scores}, _Config(), zero
    )
    assert abs(float(bundle["grpo_active_frac"]) - 0.5) < 1e-6, bundle["grpo_active_frac"]
    assert float(bundle["grpo_reward_std"]) > 0.0

    # Sign: draw K-1 of group 1 has the highest reward, so the loss must push its log-prob up, i.e.
    # d(loss)/d(logprob) < 0 there; the degenerate group 0 must get exactly zero.
    logprobs = output["grpo_logprobs"]
    grad = torch.autograd.grad(bundle["grpo_loss"], logprobs, retain_graph=True)[0]
    assert float(grad[0].abs().max()) == 0.0, "a degenerate group contributed gradient"
    assert float(grad[1, :, -1].max()) < 0.0, "the best draw's log-prob is being pushed down"
    assert float(grad[1, :, 0].min()) > 0.0, "the worst draw's log-prob is being pushed up"

    # The discount must favour the late steps: gamma^(n-1-i) rises with i.
    magnitude = grad[1, :, -1].abs()
    assert torch.all(magnitude[1:] > magnitude[:-1]), magnitude
    ratio = float(magnitude[-1] / magnitude[0])
    expected = _Config.grpo["gamma_denoising"] ** -(STEPS - 1)
    assert abs(ratio - expected) / expected < 1e-4, f"{ratio} vs {expected}"

    # A zero weight must make the whole branch inert, including when the keys are absent.
    off = ChainFlowVLALoss(grpo_weight=0.0)._grpo_loss_bundle(
        output, {"grpo_target_scores": scores}, _Config(), zero
    )
    assert all(float(v) == 0.0 for k, v in off.items() if k not in PER_SAMPLE_LOSS_KEYS)
    assert off["grpo_reward_std_sample"].numel() == 0

    # The gate's mask: one std per scene, and it must agree with the scalar `active_frac` that the
    # loss already reports -- otherwise the yaml would select a different set than the one that got
    # gradient.
    per_sample = bundle["grpo_reward_std_sample"]
    assert per_sample.shape == (scores.shape[0],), per_sample.shape
    gate_frac = float((per_sample > 1e-6).to(torch.float32).mean())
    assert abs(gate_frac - float(bundle["grpo_active_frac"])) < 1e-6, gate_frac
    print(f"  [5] loss: active_frac {float(bundle['grpo_active_frac']):.2f}, reward "
          f"{float(bundle['grpo_reward']):.4f}, std {float(bundle['grpo_reward_std']):.4f}, "
          f"advantage {float(bundle['grpo_advantage']):.4f}, logprob/dim "
          f"{float(bundle['grpo_logprob']):.4f}, last/first step grad ratio {ratio:.2f}")

    # And the gradient has to reach the DiT, not just the log-prob tensor. A fresh decoder is
    # zero-initialized at `traj_output_proj` and at every adaLN-Zero gate, so at init only those two
    # tensors can have non-zero grad -- that is an init property, not a severed graph, and
    # tools/test_grpo_sampler.py [4b] is where the perturbed 65/65 case is asserted.
    decoder.zero_grad(set_to_none=True)
    bundle["grpo_loss"].backward()
    touched = {
        n for n, p in decoder.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0
    }
    total = sum(1 for p in decoder.parameters() if p.requires_grad)
    assert touched == {"traj_output_proj.weight", "traj_output_proj.bias"}, sorted(touched)
    print(f"  [5b] grpo_loss.backward() reaches {len(touched)}/{total} decoder tensors at zero-init "
          f"(traj_output_proj only -- adaLN-Zero gates the rest)")


def test_advantage_scale(output):
    """`advantage_normalize=none` must keep the cross-scene reward scale that `group` erases.

    This is the whole mechanism of the 08.18 change, and it is invisible in a training run: both
    modes log a plausible `grpo_advantage` and a falling loss. So construct the two group kinds the
    real data contains -- one where a draw collides, one where the draws differ only in progress --
    and assert that `group` flattens them onto the same magnitude while `none` does not.
    """
    from navsim.agents.chainflow_vla.losses.loss import ChainFlowVLALoss

    loss_module = ChainFlowVLALoss(grpo_weight=1.0)
    zero = torch.zeros(())

    # Group 0: three safe draws plus one collision (noc=0 zeroes the whole reward). Group 1: all safe,
    # differing only in progress by 0.01. Those are the ~2% and ~98% of active navtrain groups.
    scores = torch.zeros(BATCH, GROUP, 7)
    scores[..., :2] = 1.0
    scores[..., 3:5] = 1.0
    scores[0, :, 2] = 0.5
    scores[0, -1, 0] = 0.0
    scores[1, :, 2] = torch.linspace(0.495, 0.505, GROUP)
    scores[..., -1] = scores[..., 0] * scores[..., 1] * scores[..., 2]

    def _per_group_advantage(**grpo_overrides):
        config = _Config()
        config.grpo = {**_Config.grpo, **grpo_overrides}
        bundle = loss_module._grpo_loss_bundle(
            output, {"grpo_target_scores": scores}, config, zero
        )
        # `grpo_advantage` is the batch mean; recover the per-group means from the gradient, which is
        # what the optimizer actually sees.
        grad = torch.autograd.grad(
            bundle["grpo_loss"], output["grpo_logprobs"], retain_graph=True
        )[0]
        # The gradient is advantage * discount / const, so the discount cancels in a ratio taken at
        # the same step. Use the last step, where the discount is exactly 1.
        return grad[0, -1].abs().mean(), grad[1, -1].abs().mean(), bundle

    unsafe_g, progress_g, bundle_group = _per_group_advantage(advantage_normalize="group")
    ratio_group = float(unsafe_g / progress_g)
    unsafe_n, progress_n, bundle_none = _per_group_advantage(
        advantage_normalize="none", advantage_scale=5.0e-3, advantage_clip=None
    )
    ratio_none = float(unsafe_n / progress_n)

    assert abs(ratio_group - 1.0) < 0.1, (
        f"group mode should flatten both kinds onto one magnitude, got {ratio_group:.3f}"
    )
    assert ratio_none > 50.0, (
        f"none mode must preserve the ~100x reward-scale gap, got {ratio_none:.1f}"
    )
    # Both groups have spread, so neither is degenerate, and one draw in eight hard-fails.
    assert float(bundle_none["grpo_active_frac"]) == 1.0
    assert abs(float(bundle_none["grpo_hard_fail_frac"]) - 1.0 / (BATCH * GROUP)) < 1e-6, \
        bundle_none["grpo_hard_fail_frac"]

    # The clip must bound the collision group without touching the progress group.
    _, progress_c, bundle_clip = _per_group_advantage(
        advantage_normalize="none", advantage_scale=5.0e-3, advantage_clip=10.0
    )
    assert abs(float(bundle_clip["grpo_advantage_max"]) - 10.0) < 1e-6, \
        bundle_clip["grpo_advantage_max"]
    assert abs(float(progress_c / progress_n) - 1.0) < 1e-6, "the clip reached the progress group"
    assert float(bundle_clip["grpo_advantage_max"]) < float(bundle_none["grpo_advantage_max"])

    try:
        _per_group_advantage(advantage_normalize="batch")
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown advantage_normalize was accepted")

    print(f"  [5c] advantage scale: unsafe/progress group gradient ratio {ratio_group:.2f} at "
          f"normalize=group vs {ratio_none:.0f} at none; |adv| mean "
          f"{float(bundle_group['grpo_advantage']):.2f} -> "
          f"{float(bundle_none['grpo_advantage']):.2f}, max "
          f"{float(bundle_none['grpo_advantage_max']):.1f}, clipped to "
          f"{float(bundle_clip['grpo_advantage_max']):.1f}, hard_fail_frac "
          f"{float(bundle_none['grpo_hard_fail_frac']):.3f}")


def main() -> int:
    decoder, proposals, vlm, ego_status_last, tokens = _build()
    print("Stage 3 GRPO forward checks (float32, CPU):")
    rollout = test_rollout_shapes(decoder, proposals, vlm, ego_status_last, tokens)
    output = test_selection_gathers(decoder, proposals, vlm, ego_status_last, tokens, rollout)
    test_loss_bundle(decoder, output)
    test_advantage_scale(output)
    test_bc_logprobs(decoder, proposals, vlm, ego_status_last, tokens)
    # Last: it perturbs every weight, so nothing after it can assert on the forward.
    test_reference_is_unregistered(decoder, proposals, vlm, ego_status_last, tokens)
    print("all passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
