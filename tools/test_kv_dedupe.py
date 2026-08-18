"""
The DiT cross-attention K/V dedupe must not change the output.

`_run_dit` used to expand the VLM context per mode before the blocks, so `to_k`/`to_v` projected
the same 2800 rows 64 times over in each of 12 blocks. K and V depend only on mode-invariant input,
so the projection is hoisted out and the modes are folded into the query axis instead --
mathematically the same thing, because attention treats query rows independently.

"Mathematically the same" is exactly the kind of claim that is wrong in the reshape. This checks the
folded path against the expanded one on the same weights and inputs.

  python tools/test_kv_dedupe.py
"""

from __future__ import annotations

import sys

import torch


def _reference_attention(attn, hidden_states, context, repeat, rotary_embedder):
    """The pre-dedupe path: expand the context, then call with context_repeat=1."""
    return attn(
        hidden_states,
        encoder_hidden_states=context.repeat_interleave(repeat, dim=0),
        rotary_embedder=rotary_embedder,
    )


def test_attention_fold():
    from navsim.agents.chainflow_vla.layers.attention import Attention

    torch.manual_seed(0)
    d_model, heads, modes, batch, q_tokens, ctx_tokens = 64, 4, 5, 3, 8, 17
    attn = Attention(query_dim=d_model, heads=heads, qk_norm=True, dropout=0.0).eval()

    hidden = torch.randn(batch * modes, q_tokens, d_model)
    context = torch.randn(batch, ctx_tokens, d_model)

    with torch.no_grad():
        reference = _reference_attention(attn, hidden, context, modes, None)
        folded = attn(hidden, encoder_hidden_states=context, context_repeat=modes)
    delta = (folded - reference).abs().max().item()
    scale = reference.abs().max().item()
    print(f"  [1] Attention fold: max|delta| = {delta:.2e} on |x| <= {scale:.2e} "
          f"(rel {delta / scale:.1e})")
    assert delta / scale < 1e-6, "folded attention disagrees with the expanded reference"

    # The repeat must be the *leading* axis, i.e. query row (b, m) maps to context b. Feeding a
    # context whose rows differ a lot makes a transposed fold produce a large error rather than a
    # small one, which is the failure mode a loose tolerance would hide.
    context_distinct = torch.randn(batch, ctx_tokens, d_model) * torch.arange(
        1, batch + 1, dtype=torch.float32
    ).view(batch, 1, 1) * 10.0
    with torch.no_grad():
        reference = _reference_attention(attn, hidden, context_distinct, modes, None)
        folded = attn(hidden, encoder_hidden_states=context_distinct, context_repeat=modes)
    delta = (folded - reference).abs().max().item()
    print(f"  [1b] with per-sample-distinct contexts: max|delta| = {delta:.2e} "
          f"on |x| <= {reference.abs().max():.2e}")
    assert delta / reference.abs().max().item() < 1e-6, "the fold has its axes transposed"

    # Guardrails must fire rather than silently compute nonsense.
    for kwargs, name in (
        ({"context_repeat": modes}, "self-attention"),
        ({"encoder_hidden_states": context, "context_repeat": modes + 1}, "wrong repeat"),
        (
            {
                "encoder_hidden_states": context,
                "context_repeat": modes,
                "attention_mask": torch.zeros(batch * modes, 1, q_tokens, ctx_tokens),
            },
            "attention mask",
        ),
    ):
        try:
            attn(hidden, **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"context_repeat must reject: {name}")
    print("  [1c] rejects self-attention, a mismatched repeat, and an attention mask")


class _Config:
    diffusion_type = "ddim"
    diffusion_num_inference_steps = 4
    ddim_num_train_timesteps = 1000
    ddim_beta_schedule = "scaled_linear"
    tf_d_model = 32
    tf_d_ffn = 64
    tf_dropout = 0.0
    diffusion_num_layers = 3
    diffusion_num_heads = 4
    diffusion_vlm_hidden_dim = 16
    diffusion_ego_status_dim = 5
    num_poses = 4
    proposal_num = 6
    diffusion_eval_noise_seed = 27
    ddim_sampling_eta = 0.0
    grpo = {"min_logprob_denoising_std": 0.1}


def test_run_dit_end_to_end():
    """The whole `_run_dit` against a hand-rolled expanded-context version of itself."""
    from navsim.agents.chainflow_vla.decoders.decoder_traj import dit as dit_mod
    from navsim.agents.chainflow_vla.decoders.decoder_traj.dit import DiffusionTrajectoryDecoder

    torch.manual_seed(0)
    decoder = DiffusionTrajectoryDecoder(_Config()).eval()
    # adaLN-Zero + a zero output head make the block outputs mode-independent at init, which would
    # make any reshape bug invisible. Perturb every zero-initialized tensor first.
    with torch.no_grad():
        for param in decoder.parameters():
            if param.abs().sum() == 0:
                param.normal_(0.0, 0.05)

    batch, modes = 3, _Config.proposal_num
    noisy = torch.randn(batch, modes, _Config.num_poses, 3)
    proposals = torch.randn(batch, modes, _Config.num_poses, 3)
    timesteps = torch.randint(0, 1000, (batch,))
    vlm = torch.randn(batch, 11, _Config.diffusion_vlm_hidden_dim)
    ego = torch.randn(batch, 5)

    with torch.no_grad():
        folded = decoder._run_dit(noisy, proposals, timesteps, vlm, ego)

    # Reference: force cond_repeat=1 by pre-expanding the context, monkeypatching the block call.
    original_forward = dit_mod.DiTBlock.forward

    def expanded_forward(self, x, cond_tokens, conditioning, *, cond_repeat=1, **kwargs):
        if cond_repeat > 1:
            cond_tokens = cond_tokens.repeat_interleave(cond_repeat, dim=0)
        return original_forward(self, x, cond_tokens, conditioning, cond_repeat=1, **kwargs)

    dit_mod.DiTBlock.forward = expanded_forward
    try:
        with torch.no_grad():
            reference = decoder._run_dit(noisy, proposals, timesteps, vlm, ego)
    finally:
        dit_mod.DiTBlock.forward = original_forward

    delta = (folded - reference).abs().max().item()
    scale = reference.abs().max().item()
    print(f"  [2] _run_dit over {_Config.diffusion_num_layers} blocks x {modes} modes: "
          f"max|delta| = {delta:.2e} on |out| <= {scale:.2e} (rel {delta / scale:.1e})")
    assert delta / scale < 1e-6, "the dedupe changed _run_dit's output"

    # Gradients must match too -- the backward is where most of the speedup comes from.
    def grads(patch: bool):
        if patch:
            dit_mod.DiTBlock.forward = expanded_forward
        try:
            decoder.zero_grad(set_to_none=True)
            decoder._run_dit(noisy, proposals, timesteps, vlm, ego).square().mean().backward()
            return {n: p.grad.clone() for n, p in decoder.named_parameters() if p.grad is not None}
        finally:
            dit_mod.DiTBlock.forward = original_forward

    folded_grads, reference_grads = grads(False), grads(True)
    assert folded_grads.keys() == reference_grads.keys()
    worst_name, worst_rel = "", 0.0
    for name, grad in folded_grads.items():
        denom = reference_grads[name].abs().max().item()
        if denom == 0:
            continue
        rel = (grad - reference_grads[name]).abs().max().item() / denom
        if rel > worst_rel:
            worst_name, worst_rel = name, rel
    print(f"  [2b] gradients over {len(folded_grads)} tensors: worst rel = {worst_rel:.2e} "
          f"({worst_name})")
    # 1e-5 rather than tighter: RMSNorm casts to float() unconditionally, so the qk_norm backward
    # reduces in float32 wherever it lands and the fold moved where that is. Training runs
    # 16-mixed, whose gradient noise is ~1e-3 relative.
    assert worst_rel < 1e-5, f"{worst_name} gradient diverged by {worst_rel:.2e}"


def main() -> int:
    print("DiT K/V dedupe equivalence (float32, CPU):")
    test_attention_fold()
    test_run_dit_end_to_end()
    print("all passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
