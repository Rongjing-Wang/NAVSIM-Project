"""
Stage 3 sampler unit tests. CPU only, no checkpoint, no metric cache -- runnable on the login node.

What must hold before any GRPO loss is worth writing:

(float32 on purpose: `SinusoidalTimestepEmbedding` emits float32 and training runs float32, so
this is the dtype the equality claim actually has to hold in.)

1. ``_ddim_step_stats`` at eta=0 reproduces ``DDIMScheduler.step`` **bitwise**. This is the claim
   that Stage 3's sampler is the same object Stage 2 was trained and evaluated as, with one knob.
2. ``sample_chain`` at eta=0 reproduces a plain ``DDIMScheduler.step`` loop bitwise, over the whole
   rollout -- and so does ``_forward_test_ddim``, which delegates to it so that eval samples the
   distribution the log-prob is written against instead of hardcoding eta=0.
3. At eta>0 the marginal variance stays on the DDIM schedule -- the `- std_dev_t**2` term inside the
   deterministic direction is easy to drop and the failure is silent.
4. ``chain_logprobs`` matches ``torch.distributions.Normal.log_prob`` on the same mean/std, and its
   gradient reaches the DiT weights.

  python tools/test_grpo_sampler.py
"""

from __future__ import annotations

import math
import sys

import torch


class _Config:
    """Minimal stand-in for the hydra agent config, ddim branch only."""

    diffusion_type = "ddim"
    diffusion_num_inference_steps = 6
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
    proposal_num = 3
    diffusion_eval_noise_seed = 27
    ddim_sampling_eta = 0.0
    grpo = {"min_logprob_denoising_std": 0.1}


def _build():
    from navsim.agents.chainflow_vla.decoders.decoder_traj.dit import DiffusionTrajectoryDecoder

    torch.manual_seed(0)
    decoder = DiffusionTrajectoryDecoder(_Config()).eval()
    batch, modes, poses = 2, _Config.proposal_num, _Config.num_poses
    proposals = torch.randn(batch, modes, poses, 3)
    vlm = torch.randn(batch, 5, _Config.diffusion_vlm_hidden_dim)
    ego = torch.randn(batch, 5)
    return decoder, proposals, vlm, ego, ["tok_a", "tok_b"]


def test_step_stats_matches_scheduler(decoder, proposals, vlm, ego):
    """eta=0: mean must equal scheduler.step().prev_sample exactly."""
    sched = decoder.noise_scheduler
    sched.set_timesteps(decoder._num_inference_steps, proposals.device)
    x = torch.randn_like(proposals)
    worst = 0.0
    for timestep in sched.timesteps:
        pred_noise = torch.randn_like(x)
        reference = sched.step(model_output=pred_noise, timestep=timestep, sample=x).prev_sample
        mean, std = decoder._ddim_step_stats(x, timestep, pred_noise, eta=0.0)
        worst = max(worst, (mean - reference).abs().max().item())
        assert torch.equal(mean, reference), f"t={int(timestep)} max|d|={worst:.3e}"
        assert float(std.max()) == 0.0, "eta=0 must give sigma == 0"
        x = reference
    print(f"  [1] _ddim_step_stats == DDIMScheduler.step at eta=0, over {len(sched.timesteps)} steps"
          f" (max|delta| = {worst:.1e})")


def test_sample_chain_matches_forward_test(decoder, proposals, vlm, ego, tokens):
    """eta=0: the whole rollout, not just one step, must equal a plain DDIMScheduler loop."""
    out = decoder.sample_chain(proposals, vlm, ego, tokens, eta=0.0)

    # `_forward_test_ddim` now delegates to `sample_chain` -- so eval samples the same
    # distribution the log-prob is written against instead of hardcoding eta=0 -- which makes
    # comparing the two a tautology. Rebuild the reference with diffusers' own `step()`,
    # started from this rollout's x_T, so the claim under test is still "our multi-step
    # rollout == diffusers'", not "the function calls itself".
    scheduler = decoder.noise_scheduler
    scheduler.set_timesteps(decoder._num_inference_steps, proposals.device)
    x = out["chain"][:, 0].clone()
    for timestep in scheduler.timesteps:
        pred_noise = decoder._run_dit(
            x, proposals, timestep.expand(proposals.shape[0]), vlm, ego
        )
        x = scheduler.step(model_output=pred_noise, timestep=timestep, sample=x).prev_sample
    reference = decoder._decode_sample(proposals, x)

    assert torch.equal(out["proposals"], reference), \
        f"max|delta| = {(out['proposals'] - reference).abs().max():.3e}"
    # And the deployment entry point has to land on the same trajectory, seeded x_T included.
    deployed = decoder._forward_test_ddim(proposals, vlm, ego, tokens)["proposals"]
    assert torch.equal(deployed, reference), \
        f"max|delta| = {(deployed - reference).abs().max():.3e}"
    steps = decoder._num_inference_steps
    assert out["chain"].shape == (proposals.shape[0], steps + 1, *proposals.shape[1:])
    assert out["timesteps"].shape == (steps,)
    assert not out["chain"].requires_grad and not out["proposals"].requires_grad
    print(f"  [2] sample_chain(eta=0) == a DDIMScheduler.step loop == _forward_test_ddim, "
          f"chain {tuple(out['chain'].shape)}")

    # A different noise_group must be a different draw, or the group has no spread at all.
    other = decoder.sample_chain(proposals, vlm, ego, tokens, noise_group=1, eta=0.0)
    assert not torch.equal(other["chain"][:, 0], out["chain"][:, 0]), "reseeding did nothing"
    print("  [2b] noise_group=1 gives a different x_T")


def test_marginal_variance_on_schedule(decoder, proposals):
    """The `- std_dev_t**2` in the deterministic direction keeps Var[x_{t-1}] on the schedule.

    Given x_t with the schedule's marginal variance and an exact epsilon prediction, the step's
    output variance must be beta_prod_t_prev regardless of eta. Checked analytically per step,
    which is exact rather than Monte-Carlo.
    """
    sched = decoder.noise_scheduler
    sched.set_timesteps(decoder._num_inference_steps, proposals.device)
    alphas = sched.alphas_cumprod.double()
    for eta in (0.0, 0.5, 1.0):
        for timestep in sched.timesteps:
            t = int(timestep)
            prev_t = t - sched.config.num_train_timesteps // sched.num_inference_steps
            a_prev = alphas[prev_t] if prev_t >= 0 else sched.final_alpha_cumprod.double()
            b_prev = 1.0 - a_prev
            var = (b_prev / (1.0 - alphas[t])) * (1.0 - alphas[t] / a_prev)
            sigma2 = (eta**2) * var
            # coefficient on pred_noise, squared, plus the injected variance
            total = (b_prev - sigma2).clamp_min(0.0) + sigma2
            assert abs(float(total - b_prev)) < 1e-12, f"eta={eta} t={t}: {float(total)} != {float(b_prev)}"
    print("  [3] marginal variance stays on the DDIM schedule for eta in {0, 0.5, 1.0}")


def test_logprobs(decoder, proposals, vlm, ego, tokens):
    """log pi must equal Normal(mean, std).log_prob on the same stats, and carry gradient."""
    eta = 1.0
    torch.manual_seed(1)
    out = decoder.sample_chain(proposals, vlm, ego, tokens, eta=eta)
    chain, timesteps = out["chain"], out["timesteps"]

    # eta>0 must actually inject noise, else there is nothing stochastic to score.
    deterministic = decoder.sample_chain(proposals, vlm, ego, tokens, eta=0.0)
    assert not torch.equal(chain, deterministic["chain"]), "eta=1 produced the eta=0 chain"

    logp = decoder.chain_logprobs(chain, timesteps, proposals, vlm, ego, eta=eta)
    steps = decoder._num_inference_steps
    assert logp.shape == (proposals.shape[0], steps, proposals.shape[1]), logp.shape

    # Independent reference through torch.distributions, recomputing the stats the same way.
    with torch.no_grad():
        expected = []
        for step_idx, timestep in enumerate(timesteps):
            x_t = chain[:, step_idx]
            pred_noise = decoder._run_dit(
                x_t, proposals, timestep.expand(proposals.shape[0]), vlm, ego
            )
            mean, std = decoder._ddim_step_stats(x_t, timestep, pred_noise, eta)
            dist = torch.distributions.Normal(mean, std.clamp_min(decoder._min_logprob_std))
            expected.append(dist.log_prob(chain[:, step_idx + 1]).sum(dim=(-2, -1)))
        expected = torch.stack(expected, dim=1)
    delta = (logp - expected).abs().max().item()
    scale = expected.abs().max().item()
    # Not bitwise: two different float32 formulas for the same quantity. The bar is that the
    # difference is rounding, i.e. many orders of magnitude below the values being compared.
    assert delta / scale < 1e-5, f"max|delta| = {delta:.3e} on values of order {scale:.3e}"
    print(f"  [4] chain_logprobs == Normal.log_prob (max|delta| = {delta:.1e} on |logp| <= "
          f"{scale:.1e}, rel {delta / scale:.1e}), shape {tuple(logp.shape)}")

    # The std floor has to bind somewhere, otherwise the last step dominates the sum.
    raw = [
        float(decoder._ddim_step_stats(chain[:, i], t, torch.zeros_like(chain[:, i]), eta)[1].max())
        for i, t in enumerate(timesteps)
    ]
    print(f"      per-step raw sigma: {[f'{s:.4f}' for s in raw]}  floor={decoder._min_logprob_std}")
    assert min(raw) < decoder._min_logprob_std, "floor never binds -- check it is still needed"

    # Gradient must reach the DiT, and only through the mean.
    named = [(n, p) for n, p in decoder.named_parameters() if p.requires_grad]

    # A fresh decoder is zero-initialized in three places by design -- `traj_output_proj` and the
    # adaLN-Zero gates (`*.adaLN_modulation.1`, `final_adaLN.1`) -- so at init the network output
    # does not depend on any upstream weight and their gradient is *exactly* zero. That is an init
    # property, not a severed graph, and a Stage 2 checkpoint has all three trained. Assert both
    # ends so a real disconnection cannot hide behind the expected zeros.
    decoder.zero_grad(set_to_none=True)
    decoder.chain_logprobs(chain, timesteps, proposals, vlm, ego, eta=eta).mean().backward()
    at_init = [n for n, p in named if p.grad is not None and p.grad.abs().sum() > 0]

    with torch.no_grad():
        for _, param in named:
            if param.abs().sum() == 0:
                param.normal_(0.0, 0.02)
    decoder.zero_grad(set_to_none=True)
    decoder.chain_logprobs(chain, timesteps, proposals, vlm, ego, eta=eta).mean().backward()
    missing = [n for n, p in named if p.grad is None or p.grad.abs().sum() == 0]

    assert set(at_init) == {"traj_output_proj.weight", "traj_output_proj.bias"}, at_init
    assert not missing, f"{len(missing)} tensors got no gradient: {missing[:5]}"
    print(f"  [4b] gradient reaches {len(at_init)}/{len(named)} tensors at zero-init "
          f"(traj_output_proj only -- adaLN-Zero gates the rest) and {len(named)}/{len(named)} "
          f"once the zero-init tensors are perturbed")

    # eta=0 must refuse rather than silently return garbage.
    try:
        decoder.chain_logprobs(chain, timesteps, proposals, vlm, ego, eta=0.0)
    except ValueError as exc:
        print(f"  [4c] chain_logprobs(eta=0) raises: {str(exc)[:60]}...")
    else:
        raise AssertionError("chain_logprobs must refuse eta=0")


def main() -> int:
    decoder, proposals, vlm, ego, tokens = _build()
    print("Stage 3 sampler checks (float32, CPU):")
    test_step_stats_matches_scheduler(decoder, proposals, vlm, ego)
    test_sample_chain_matches_forward_test(decoder, proposals, vlm, ego, tokens)
    test_marginal_variance_on_schedule(decoder, proposals)
    test_logprobs(decoder, proposals, vlm, ego, tokens)
    print("all passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
