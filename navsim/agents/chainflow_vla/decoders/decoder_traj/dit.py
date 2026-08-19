from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.utils.checkpoint

from navsim.agents.chainflow_vla.layers.attention import Attention
from navsim.agents.chainflow_vla.layers.timm_layers import Mlp
from navsim.agents.chainflow_vla.utils import forward_timing, pylogger
from navsim.agents.chainflow_vla.utils.embeddings import RotaryEmbedding, SinusoidalTimestepEmbedding
from navsim.agents.chainflow_vla.utils.sampling import FlowMatchingTimeSampler, initial_inference_noise
from navsim.agents.chainflow_vla.utils.utils import (
    ARProposalEncoder,
    WaypointActionEncoder,
    grpo_setting,
)

log = pylogger.get_pylogger(__name__)

_LOG_TWO_PI = math.log(2.0 * math.pi)


class DiTBlock(nn.Module):
    """Single DiT block with adaLN-Zero self-attention, cross-attention, and FFN."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ffn: int,
        dropout: float = 0.0,
        attention_mode: str = "full",
    ):
        super().__init__()
        if attention_mode not in {"full", "self", "cross"}:
            raise ValueError(f"Unsupported attention_mode: {attention_mode}.")

        self.has_self_attn = attention_mode in {"full", "self"}
        self.has_cross_attn = attention_mode in {"full", "cross"}

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 9 * d_model),
        )
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        if self.has_self_attn:
            self.self_attn = Attention(query_dim=d_model, heads=num_heads, dropout=dropout)

        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        if self.has_cross_attn:
            self.cross_attn = Attention(query_dim=d_model, heads=num_heads, dropout=dropout)

        self.norm3 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ffn),
            nn.GELU(),
            nn.Linear(d_ffn, d_model),
        )

    @staticmethod
    def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return x * (1.0 + scale) + shift

    def forward(
        self,
        x: torch.Tensor,
        cond_tokens: torch.Tensor,
        conditioning: torch.Tensor,
        rotary_embedder: Optional[nn.Module] = None,
        query_token_count: Optional[int] = None,
        cond_repeat: int = 1,
    ) -> torch.Tensor:
        mod_params = self.adaLN_modulation(conditioning)
        shift1, scale1, gate1, shift2, scale2, gate2, shift3, scale3, gate3 = mod_params.chunk(9, dim=-1)

        shift1, scale1, gate1 = shift1.unsqueeze(1), scale1.unsqueeze(1), gate1.unsqueeze(1)
        shift2, scale2, gate2 = shift2.unsqueeze(1), scale2.unsqueeze(1), gate2.unsqueeze(1)
        shift3, scale3, gate3 = shift3.unsqueeze(1), scale3.unsqueeze(1), gate3.unsqueeze(1)

        if self.has_self_attn:
            h = self.modulate(self.norm1(x), shift1, scale1)
            h = self.self_attn(h, rotary_embedder=rotary_embedder)
            x = x + gate1 * h

        if self.has_cross_attn:
            if query_token_count is None or query_token_count >= x.shape[1]:
                h = self.modulate(self.norm2(x), shift2, scale2)
                h = self.cross_attn(
                    h,
                    encoder_hidden_states=cond_tokens,
                    rotary_embedder=rotary_embedder,
                    context_repeat=cond_repeat,
                )
                x = x + gate2 * h
            else:
                x_query = x[:, :query_token_count]
                h = self.modulate(self.norm2(x_query), shift2, scale2)
                h = self.cross_attn(
                    h,
                    encoder_hidden_states=cond_tokens,
                    rotary_embedder=rotary_embedder,
                    context_repeat=cond_repeat,
                )
                x = torch.cat((x_query + gate2 * h, x[:, query_token_count:]), dim=1)

        h = self.modulate(self.norm3(x), shift3, scale3)
        return x + gate3 * self.ffn(h)


class DiffusionTrajectoryDecoder(nn.Module):
    """DiT-based diffusion trajectory decoder operating in AR proposal delta space."""

    def __init__(self, config):
        super().__init__()
        self._config = config
        self._num_poses = int(config.num_poses)
        self._d_model = int(config.tf_d_model)
        self._d_ffn = int(config.tf_d_ffn)

        self._diffusion_type = str(getattr(config, "diffusion_type", "ddim")).lower()
        if self._diffusion_type not in {"ddim", "flow_matching"}:
            raise ValueError(
                f"Unsupported diffusion_type: {self._diffusion_type}. "
                "Expected 'ddim' or 'flow_matching'."
            )

        if self._diffusion_type == "ddim":
            try:
                from diffusers.schedulers import DDIMScheduler
            except ImportError as exc:
                raise ImportError(
                    "diffusers is required when diffusion_type='ddim'. "
                    "Install project dependencies or use diffusion_type='flow_matching'."
                ) from exc
            self._num_train_timesteps = int(getattr(config, "ddim_num_train_timesteps", 1000))
            self.noise_scheduler = DDIMScheduler(
                num_train_timesteps=self._num_train_timesteps,
                beta_schedule=str(getattr(config, "ddim_beta_schedule", "scaled_linear")),
                prediction_type="epsilon",
                clip_sample=False,
            )
        else:
            self._num_train_timesteps = None
            self.noise_scheduler = None

        self._num_inference_steps = int(getattr(config, "diffusion_num_inference_steps", 10))
        self._flow_time_sampler = FlowMatchingTimeSampler(
            num_timestep_buckets=int(getattr(config, "flow_matching_num_timestep_buckets", 1000)),
            noise_scale=float(getattr(config, "flow_matching_noise_scale", 0.999)),
            beta_alpha=float(getattr(config, "flow_matching_noise_beta_alpha", 1.5)),
            beta_beta=float(getattr(config, "flow_matching_noise_beta_beta", 1.0)),
        )
        self._delta_scale = float(getattr(config, "diffusion_delta_scale", 1.0))
        eval_noise_seed = getattr(config, "diffusion_eval_noise_seed", None)
        if eval_noise_seed is None or str(eval_noise_seed).lower() in {"", "none", "null"}:
            self._eval_noise_seed = None
        else:
            self._eval_noise_seed = int(eval_noise_seed)

        self._use_ar_proposal_tokens = bool(getattr(config, "diffusion_use_ar_proposal_tokens", False))
        # Reward-weighted regression: instead of denoising towards the human trajectory, denoise
        # towards the decoder's own samples, weighted by their simulator reward. See
        # `_forward_train_rwr`.
        self._rwr_enabled = bool(getattr(config, "rwr_enabled", False))
        # How many samples each anchor gets. The reward can only be turned into a per-mode target
        # by comparing samples that share a conditioning, and every mode here is conditioned on
        # its own frozen AR anchor -- so the comparison group has to be one anchor's G draws, not
        # the 64 anchors. With G=1 there is nothing to compare and the target of every mode is the
        # sample it already produced, which is a fixed point: measured over a full 2-epoch run it
        # moved navtest by -0.0002.
        self._rwr_group_size = int(getattr(config, "rwr_group_size", 2))
        if self._rwr_enabled and self._rwr_group_size < 2:
            raise ValueError(
                f"rwr_group_size must be >= 2, got {self._rwr_group_size}: a single sample per "
                "anchor gives the reward nothing to rank and the objective becomes a fixed point."
            )
        # Off by default so stage2 is bit-identical; stage4 needs it because G draws multiply the
        # mode dimension and the 12 blocks' cross-attention activations no longer fit.
        self._grad_checkpointing = bool(getattr(config, "diffusion_grad_checkpointing", False))
        # Diagnostic only, eval path: draw K sample sets with the deployment sampler so the
        # simulator can measure the reward spread *within* one anchor. That spread is the GRPO
        # precondition -- the 0.046 oracle gap is measured across the 64 anchors, which is a
        # different quantity and cannot stand in for it. 0 or 1 leaves the eval path untouched.
        self._noise_group_diagnostic = int(getattr(config, "diffusion_noise_group_diagnostic", 0) or 0)
        # DDIM's stochastic form. At eta=0 the x_T -> x_0 map is deterministic, so the only random
        # node is the initial noise and there is no per-step density to write a policy ratio
        # against. eta>0 makes each step a diagonal Gaussian whose mean and sigma are both known in
        # closed form, which is what makes log pi computable. Stage 2 and eval keep 0.0 so their
        # behaviour is bit-identical; Stage 3 raises it.
        self._shape_logged = False
        self._sampling_eta = float(getattr(config, "ddim_sampling_eta", 0.0))
        # The eta the *deployment* sampler runs at, which need not be the training one. Stage 3 must
        # train at eta>0 to have a density, but at eta>0 every DDIM step draws from the global RNG,
        # so a score depends on how the run was sharded -- measured 0.00117 between 6 and 8 eval
        # ranks on identical weights, i.e. the size of a whole training epoch's effect. Stage 3
        # therefore deploys and validates at 0.0, where the only random node is the per-token seeded
        # x_T. That also leaves the training RNG stream untouched by the val loop, so turning
        # validation on does not change the trajectory of the run.
        # Unset falls back to the training eta, which is what every pre-Stage-3 config relies on.
        eval_eta = getattr(config, "ddim_eval_sampling_eta", None)
        self._eval_sampling_eta = self._sampling_eta if eval_eta is None else float(eval_eta)
        # Floor on the per-step sigma used *only* in the log-prob. The last DDIM step has variance
        # ~0, so its log N would dominate the sum with a number that says nothing about the policy.
        # Lives in the nested `grpo` block, which is where every other Stage 3 knob lives.
        grpo_cfg = getattr(config, "grpo", None) or {}
        self._min_logprob_std = float(grpo_setting(grpo_cfg, "min_logprob_denoising_std", 0.1))
        self._grpo_enabled = bool(grpo_setting(grpo_cfg, "enabled", False))
        self._grpo_group_size = int(grpo_setting(grpo_cfg, "group_size", 8))
        self._grpo_bc_coef = float(grpo_setting(grpo_cfg, "bc_coef", 0.0))
        # How many of the 64 modes the BC anchor is evaluated on per step. The anchor holds the
        # whole distribution, but it is a leash rather than the objective, and a fresh random
        # subset each step is an unbiased estimate of the same mean at 1/8 of the cost.
        self._grpo_bc_num_modes = int(grpo_setting(grpo_cfg, "bc_num_modes", 8))
        self._reference: List["DiffusionTrajectoryDecoder"] = []
        if self._grpo_enabled:
            if self._diffusion_type != "ddim":
                raise ValueError(
                    f"GRPO needs diffusion_type='ddim', got {self._diffusion_type!r}: the policy "
                    "ratio is written against DDIM's closed-form per-step Gaussian."
                )
            if self._sampling_eta <= 0.0:
                raise ValueError(
                    "GRPO needs ddim_sampling_eta > 0: at eta=0 every DDIM step is a Dirac delta "
                    "and there is no per-step density to differentiate."
                )
            if self._grpo_group_size < 2:
                raise ValueError(
                    f"grpo.group_size must be >= 2, got {self._grpo_group_size}: the advantage is "
                    "a draw's reward minus its own group's mean, which is identically 0 at K=1."
                )

        self.action_encoder = WaypointActionEncoder(action_dim=3, hidden_size=self._d_model)
        self.traj_output_proj = nn.Linear(self._d_model, 3)
        nn.init.zeros_(self.traj_output_proj.weight)
        nn.init.zeros_(self.traj_output_proj.bias)

        vlm_hidden_dim = int(getattr(config, "diffusion_vlm_hidden_dim", 1536))
        self.vlm_feature_encoder = nn.Linear(vlm_hidden_dim, self._d_model)
        self.init_fusion_projector = nn.Linear(self._d_model * 2, self._d_model)
        if self._use_ar_proposal_tokens:
            self.ar_proposal_encoder = ARProposalEncoder(
                action_dim=3,
                hidden_size=self._d_model,
                horizon=self._num_poses,
            )
            self.ar_proposal_token_type_embed = nn.Parameter(torch.empty(2, self._d_model))
            nn.init.normal_(self.ar_proposal_token_type_embed, mean=0.0, std=0.02)

        self.time_embed = nn.Sequential(
            SinusoidalTimestepEmbedding(self._d_model),
            nn.Linear(self._d_model, self._d_model * 4),
            nn.GELU(),
            nn.Linear(self._d_model * 4, self._d_model),
        )

        ego_status_dim = int(getattr(config, "diffusion_ego_status_dim", 11))
        self.ego_status_encoder = Mlp(
            in_features=ego_status_dim,
            hidden_features=self._d_ffn,
            out_features=self._d_model,
            norm_layer=nn.LayerNorm,
        )

        num_layers = int(getattr(config, "diffusion_num_layers", 4))
        num_heads = int(getattr(config, "diffusion_num_heads", 8))
        if self._d_model % num_heads != 0:
            raise ValueError(
                f"tf_d_model={self._d_model} must be divisible by diffusion_num_heads={num_heads}."
            )
        head_dim = self._d_model // num_heads
        self.position_embedding = nn.Embedding(self._num_poses, self._d_model)
        nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)
        self.rotary_embedder = RotaryEmbedding(dim=head_dim, max_position_embeddings=self._num_poses)

        diffusion_ffn = int(getattr(config, "diffusion_d_ffn", self._d_ffn))
        dropout = float(getattr(config, "tf_dropout", 0.0))
        self.blocks = nn.ModuleList(
            [
                DiTBlock(self._d_model, num_heads, diffusion_ffn, dropout=dropout)
                for _ in range(num_layers)
            ]
        )

        self.final_norm = nn.LayerNorm(self._d_model, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(self._d_model, 2 * self._d_model),
        )
        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)

    def _expand_by_mode(self, x: torch.Tensor, num_modes: int) -> torch.Tensor:
        return x[:, None].expand(-1, num_modes, *x.shape[1:]).reshape(
            x.shape[0] * num_modes, *x.shape[1:]
        )

    def _add_waypoint_position(self, tokens: torch.Tensor) -> torch.Tensor:
        pos_ids = torch.arange(tokens.shape[1], device=tokens.device)
        return tokens + self.position_embedding(pos_ids).to(dtype=tokens.dtype)

    def _init_noise(
        self,
        noisy_sample: torch.Tensor,
        vlm_pooled: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, num_modes, num_poses, _ = noisy_sample.shape
        delta_flat = noisy_sample.reshape(batch_size * num_modes, num_poses, 3)
        noise_tokens = self._add_waypoint_position(self.action_encoder(delta_flat, timesteps))
        vlm_tokens = vlm_pooled[:, None, :].expand_as(noise_tokens)
        return self.init_fusion_projector(torch.cat((noise_tokens, vlm_tokens), dim=-1))

    def _append_ar_proposal_tokens(
        self,
        hidden_states: torch.Tensor,
        proposals: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, num_modes = proposals.shape[:2]
        proposals_flat = proposals.reshape(batch_size * num_modes, self._num_poses, 3)
        proposal_tokens = self._add_waypoint_position(self.ar_proposal_encoder(proposals_flat))
        token_type = self.ar_proposal_token_type_embed.to(
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
        hidden_states = hidden_states + token_type[0].view(1, 1, -1)
        proposal_tokens = proposal_tokens.to(dtype=hidden_states.dtype) + token_type[1].view(1, 1, -1)
        return torch.cat((hidden_states, proposal_tokens), dim=1)

    @torch.no_grad()
    def _compute_winner_idx(self, proposals: torch.Tensor, gt_trajectory: torch.Tensor) -> torch.Tensor:
        batch_size, num_modes, num_poses, state_dim = proposals.shape
        gt_exp = gt_trajectory[:, None, :, :].expand(batch_size, num_modes, num_poses, state_dim)
        per_mode_l1 = (proposals.detach() - gt_exp).abs().mean(dim=(2, 3))
        return per_mode_l1.argmin(dim=1)

    def _run_dit(
        self,
        noisy_sample: torch.Tensor,
        proposals: torch.Tensor,
        timesteps: torch.Tensor,
        vlm_hidden_state: Optional[torch.Tensor],
        ego_status_feature: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if vlm_hidden_state is None or ego_status_feature is None:
            raise ValueError("Diffusion decoder requires `vlm_hidden_state` and `ego_status_feature`.")
        
        batch_size, num_modes, _, _ = noisy_sample.shape
        
        conditioning = self.time_embed(timesteps)
        ego_condition = self.ego_status_encoder(
            ego_status_feature.to(device=conditioning.device, dtype=conditioning.dtype)
        )
        vlm_tokens = self.vlm_feature_encoder(vlm_hidden_state.detach().float())
        
        conditioning = self._expand_by_mode(conditioning + ego_condition, num_modes)
        # `vlm_tokens` stays unexpanded: the cross-attention context does not depend on the mode,
        # so the blocks take `cond_repeat` and fold the modes into the query axis instead. Expanding
        # here would make every block project the same context `num_modes` times over.
        vlm_pooled = self._expand_by_mode(vlm_tokens.mean(dim=1), num_modes)
        
        timesteps_flat = timesteps[:, None].expand(-1, num_modes).reshape(batch_size * num_modes) ##
        hidden_states = self._init_noise(noisy_sample, vlm_pooled, timesteps_flat)

        forward_timing.mark("dit_cond")
        if forward_timing.ENABLED and not self._shape_logged:
            self._shape_logged = True
            log.info(
                "DIT_SHAPE query=%s cond=%s shared across %s modes",
                tuple(hidden_states.shape),
                tuple(vlm_tokens.shape),
                num_modes,
            )

        query_token_count = None
        if self._use_ar_proposal_tokens:
            hidden_states = self._append_ar_proposal_tokens(hidden_states, proposals)
            query_token_count = self._num_poses
        # Recomputing each block in backward instead of storing its internals. Far less pressing
        # now that the keys are projected once per sample rather than once per mode, but the block
        # boundaries are still the smallest thing to keep. The sampler runs under no_grad and is
        # unaffected.
        use_checkpointing = self._grad_checkpointing and torch.is_grad_enabled()
        for block in self.blocks:
            if use_checkpointing:
                hidden_states = torch.utils.checkpoint.checkpoint(
                    block,
                    hidden_states,
                    vlm_tokens,
                    conditioning,
                    rotary_embedder=self.rotary_embedder,
                    query_token_count=query_token_count,
                    cond_repeat=num_modes,
                    use_reentrant=False,
                )
            else:
                hidden_states = block(
                    hidden_states,
                    vlm_tokens,
                    conditioning,
                    rotary_embedder=self.rotary_embedder,
                    query_token_count=query_token_count,
                    cond_repeat=num_modes,
                )
        if query_token_count is not None:
            hidden_states = hidden_states[:, :query_token_count]

        forward_timing.mark("dit_blocks")
        shift, scale = self.final_adaLN(conditioning).chunk(2, dim=-1)
        hidden_states = DiTBlock.modulate(
            self.final_norm(hidden_states), shift.unsqueeze(1), scale.unsqueeze(1)
        )
        return self.traj_output_proj(hidden_states).reshape(
            batch_size, num_modes, self._num_poses, 3
        )

    def _normalize_target(self, target: torch.Tensor) -> torch.Tensor:
        return target / self._delta_scale

    def _decode_sample(self, proposals: torch.Tensor, pred_normed: torch.Tensor) -> torch.Tensor:
        return proposals + pred_normed * self._delta_scale

    def _predict_x0_from_epsilon(
        self,
        noisy_sample: torch.Tensor,
        timesteps: torch.Tensor,
        pred_noise: torch.Tensor,
    ) -> torch.Tensor:
        if self.noise_scheduler is None:
            raise RuntimeError("DDIM scheduler is not initialized.")
        alphas_cumprod = self.noise_scheduler.alphas_cumprod.to(
            device=noisy_sample.device,
            dtype=noisy_sample.dtype,
        )
        alpha_prod_t = alphas_cumprod[timesteps].reshape(-1, 1, 1, 1)
        beta_prod_t = 1.0 - alpha_prod_t
        return (noisy_sample - beta_prod_t.sqrt() * pred_noise) / alpha_prod_t.sqrt().clamp_min(1e-12)

    def _ddim_step_stats(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor,
        pred_noise: torch.Tensor,
        eta: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Mean and std of one DDIM step, ``p(x_{t-1} | x_t)``, as a diagonal Gaussian.

        Reimplemented rather than reusing ``DDIMScheduler.step`` because the policy gradient needs
        the *mean* as a differentiable function of the network output, and ``step`` only returns the
        already-sampled ``prev_sample``. Every line mirrors diffusers 0.36's ``step`` so that at
        ``eta=0`` this reproduces the deployment sampler bit for bit -- there is a test for that.

        ``timestep`` is a scalar tensor: DDIM's step size comes from
        ``num_train_timesteps // num_inference_steps``, which is a property of the schedule, so all
        entries of a batch are always on the same step.
        """
        if self.noise_scheduler is None:
            raise RuntimeError("DDIM scheduler is not initialized.")
        scheduler = self.noise_scheduler

        # The alphas buffer is NOT cast to `sample.dtype`. `DDIMScheduler.step` indexes it in its
        # own dtype (float32) and lets torch promote at each binary op, so upcasting it here -- more
        # accurate though it is -- shifts the result by ~2e-7 and breaks bitwise equality with the
        # deployment sampler. Every operator order and every `** 0.5` vs `.sqrt()` choice below is
        # likewise copied from diffusers 0.36 for the same reason.
        alphas_cumprod = scheduler.alphas_cumprod
        t = int(timestep)
        prev_t = t - scheduler.config.num_train_timesteps // scheduler.num_inference_steps
        alpha_prod_t = alphas_cumprod[t]
        alpha_prod_t_prev = alphas_cumprod[prev_t] if prev_t >= 0 else scheduler.final_alpha_cumprod
        beta_prod_t = 1 - alpha_prod_t

        pred_original_sample = (sample - beta_prod_t ** (0.5) * pred_noise) / alpha_prod_t ** (0.5)

        variance = scheduler._get_variance(t, prev_t)
        std_dev_t = eta * variance ** (0.5)

        # The `- std_dev_t**2` is what keeps the marginal variance on the schedule as eta grows:
        # whatever the stochastic term injects is taken back out of the deterministic direction.
        pred_sample_direction = (1 - alpha_prod_t_prev - std_dev_t**2) ** (0.5) * pred_noise
        mean = alpha_prod_t_prev ** (0.5) * pred_original_sample + pred_sample_direction

        std = torch.as_tensor(std_dev_t, device=mean.device, dtype=mean.dtype).expand_as(mean)
        return mean, std

    def _sample_initial_noise(
        self,
        batch_size: int,
        num_modes: int,
        proposals: torch.Tensor,
        scenario_tokens: Optional[Any],
        noise_group: int = 0,
    ) -> torch.Tensor:
        shape = (batch_size, num_modes, self._num_poses, 3)
        if noise_group > 0 and scenario_tokens is not None:
            # Group 0 has to stay the deployment draw, so only the extra groups are reseeded. The
            # seed is a function of (token, group), which makes the comparison set the same on
            # every epoch -- the samples it decodes to still move with the policy.
            scenario_tokens = [f"{token}#rwr{noise_group}" for token in scenario_tokens]
        return initial_inference_noise(
            shape=shape,
            device=proposals.device,
            dtype=proposals.dtype,
            eval_noise_seed=self._eval_noise_seed,
            scenario_tokens=scenario_tokens,
            training=self.training,
        )

    def _forward_train_ddim(
        self,
        proposals: torch.Tensor,
        gt_delta: torch.Tensor,
        gt_trajectory: torch.Tensor,
        vlm_hidden_state: Optional[torch.Tensor],
        ego_status_feature: Optional[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        batch_size = proposals.shape[0]
        target_normed = self._normalize_target(gt_delta)
        if self._num_train_timesteps is None or self.noise_scheduler is None:
            raise RuntimeError("DDIM scheduler is not initialized.")
        timesteps = torch.randint(
            0,
            self._num_train_timesteps,
            (batch_size,),
            device=proposals.device,
            dtype=torch.long,
        )
        noise = torch.randn_like(target_normed)
        noisy_sample = self.noise_scheduler.add_noise(
            original_samples=target_normed,
            noise=noise,
            timesteps=timesteps,
        )
        pred_noise = self._run_dit(noisy_sample, proposals, timesteps, vlm_hidden_state, ego_status_feature)
        pred_sample_normed = self._predict_x0_from_epsilon(noisy_sample, timesteps, pred_noise)
        decoded_proposals = self._decode_sample(proposals, pred_sample_normed)
        winner_idx = self._compute_winner_idx(proposals, gt_trajectory)
        return {
            "proposals": decoded_proposals,
            "pred_delta_normed": pred_noise,
            "target_delta_normed": noise,
            "winner_idx": winner_idx,
        }

    def _sample_for_reward(
        self,
        proposals: torch.Tensor,
        vlm_hidden_state: Optional[torch.Tensor],
        ego_status_feature: Optional[torch.Tensor],
        scenario_tokens: Optional[Any],
    ) -> torch.Tensor:
        """
        Draw ``G`` proposal sets with the deployment sampler, ``[batch, G, modes, poses, 3]``.

        Runs in eval mode on purpose. The train branch reconstructs a ground-truth-noised sample
        in one step, so its output is not what the simulator will ever be asked to score; and
        eval mode is also what seeds the initial noise per scenario token, making group 0 exactly
        the trajectory set this scene gets at deployment.

        Why several groups. The reward has to be turned into a per-mode target, and a mode can
        only be told "produce that instead" if the alternative came from the same conditioning --
        here, its own frozen AR anchor. Ranking the 64 modes against each other ranks 64
        *conditionings*, which no per-mode target can act on: that is what made the first version
        of this stage a fixed point. Ranking one anchor's G draws against each other is the
        comparison the target can express.
        """
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                groups = [
                    self._forward_test_ddim(
                        proposals,
                        vlm_hidden_state,
                        ego_status_feature,
                        scenario_tokens,
                        noise_group=group_idx,
                    )["proposals"]
                    for group_idx in range(self._rwr_group_size)
                ]
        finally:
            self.train(was_training)
            # Under AMP, autocast caches the fp16 copy it makes of every nn.Linear weight and
            # reuses it for the rest of the enclosing autocast region. The casts above were made
            # under no_grad, so the cached copies carry no grad_fn, and the training pass that
            # follows inherits them -- which silently cut the gradient to all 214 Linear tensors
            # of this decoder while leaving the 51 norm/embedding ones (not on autocast's cast
            # list) connected. That is what made runs 1 and 2 no-ops, and what DDP was reporting
            # as unused parameters. Clearing the cache here forces the training pass to cast
            # again, with grad.
            torch.clear_autocast_cache()
        return torch.stack(groups, dim=1)

    def _forward_train_rwr(
        self,
        proposals: torch.Tensor,
        sampled: torch.Tensor,
        vlm_hidden_state: Optional[torch.Tensor],
        ego_status_feature: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        Denoising loss of each mode against each of its own ``G`` samples, ``[batch, G, modes]``.

        All ``G`` are computed rather than only the best one because which is best depends on the
        simulator reward, and that is not known until the loss runs -- the selection over ``G``
        happens there. The timestep and the noise draw are shared across the group so its entries
        differ only by their target.

        No mode is ever given another mode's sample: the target is always something this anchor
        produced, so it is inside the delta range the network already emits, and the frozen
        anchors stay the thing that keeps the 64 outputs distinct.
        """
        if self._num_train_timesteps is None or self.noise_scheduler is None:
            raise RuntimeError("DDIM scheduler is not initialized.")
        batch_size, group_size, num_modes = sampled.shape[:3]
        anchors = proposals[:, None].expand(-1, group_size, -1, -1, -1)
        flat_shape = (batch_size, group_size * num_modes, self._num_poses, 3)
        anchors_flat = anchors.reshape(flat_shape)
        target_normed = self._normalize_target(sampled - anchors).detach().reshape(flat_shape)
        # One timestep per scene, broadcast over modes: `_run_dit` embeds a `[batch]` timestep and
        # expands it, so per-mode timesteps would need a wider change for no benefit here.
        timesteps = torch.randint(
            0,
            self._num_train_timesteps,
            (batch_size,),
            device=proposals.device,
            dtype=torch.long,
        )
        # The reshape above is group-major, so repeating a per-mode draw `group_size` times gives
        # every group the same noise for the same mode.
        noise = torch.randn_like(target_normed[:, :num_modes]).repeat(1, group_size, 1, 1)
        noisy_sample = self.noise_scheduler.add_noise(
            original_samples=target_normed,
            noise=noise,
            timesteps=timesteps,
        )
        pred_noise = self._run_dit(
            noisy_sample, anchors_flat, timesteps, vlm_hidden_state, ego_status_feature
        )
        return ((pred_noise - noise) ** 2).mean(dim=(-2, -1)).reshape(
            batch_size, group_size, num_modes
        )

    def _forward_test_ddim(
        self,
        proposals: torch.Tensor,
        vlm_hidden_state: Optional[torch.Tensor],
        ego_status_feature: Optional[torch.Tensor],
        scenario_tokens: Optional[Any],
        noise_group: int = 0,
    ) -> Dict[str, torch.Tensor]:
        """
        The deployment sampler. One code path with the training rollout, on purpose.

        This used to run its own ``scheduler.step()`` loop, which hardcodes ``eta=0`` -- so a Stage 3
        config asking for ``ddim_sampling_eta=1.0`` trained one distribution and deployed another,
        and the objective would have been optimizing a policy that is never run. Delegating means
        eval samples from exactly the distribution ``chain_logprobs`` writes its density against.

        At eta=0 this is bit-identical to the old loop: ``_ddim_step_stats`` reproduces
        ``DDIMScheduler.step`` exactly there (tools/test_grpo_sampler.py [1]), and the stochastic
        term is skipped. Every eta=0 number ever measured still reproduces.

        ``_eval_sampling_eta`` rather than ``_sampling_eta``: the two coincide unless a config sets
        ``ddim_eval_sampling_eta``, which Stage 3 does so that it can train at eta=1 and deploy at
        the reproducible eta=0.
        """
        return {
            "proposals": self.sample_chain(
                proposals,
                vlm_hidden_state,
                ego_status_feature,
                scenario_tokens,
                noise_group=noise_group,
                eta=self._eval_sampling_eta,
            )["proposals"]
        }

    @torch.no_grad()
    def sample_chain(
        self,
        proposals: torch.Tensor,
        vlm_hidden_state: Optional[torch.Tensor],
        ego_status_feature: Optional[torch.Tensor],
        scenario_tokens: Optional[Any],
        noise_group: int = 0,
        eta: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        One stochastic DDIM rollout, returning the whole chain so its log-prob can be recomputed.

        The chain is detached on the way out and that is deliberate, not an oversight: the reward is
        a non-differentiable simulator call, so the gradient cannot flow through the sampled
        trajectory. It flows through ``log pi(x_{t-1} | x_t)`` instead, which
        :meth:`chain_logprobs` recomputes on this fixed chain. Backpropagating through the sampler
        into a black-box reward is the formulation that has no gradient at all.

        Returns ``chain`` of shape ``[batch, steps + 1, modes, poses, 3]`` in the *normalized* delta
        space the network operates in (``chain[:, 0]`` is x_T, ``chain[:, -1]`` is x_0), the
        ``timesteps`` actually used, and the decoded ``proposals``.
        """
        if self.noise_scheduler is None:
            raise RuntimeError("DDIM scheduler is not initialized.")
        eta = self._sampling_eta if eta is None else float(eta)
        batch_size, num_modes = proposals.shape[:2]
        self.noise_scheduler.set_timesteps(self._num_inference_steps, proposals.device)

        x = self._sample_initial_noise(
            batch_size, num_modes, proposals, scenario_tokens, noise_group=noise_group
        )
        chain: List[torch.Tensor] = [x]
        used_timesteps: List[torch.Tensor] = []
        for timestep_scalar in self.noise_scheduler.timesteps:
            timesteps = timestep_scalar.expand(batch_size).to(proposals.device)
            pred_noise = self._run_dit(x, proposals, timesteps, vlm_hidden_state, ego_status_feature)
            mean, std = self._ddim_step_stats(x, timestep_scalar, pred_noise, eta)
            x = mean if eta == 0.0 else mean + std * torch.randn_like(mean)
            chain.append(x)
            used_timesteps.append(timestep_scalar.to(proposals.device))

        return {
            "chain": torch.stack(chain, dim=1).detach(),
            "timesteps": torch.stack(used_timesteps),
            "proposals": self._decode_sample(proposals, x).detach(),
        }

    def chain_logprobs(
        self,
        chain: torch.Tensor,
        timesteps: torch.Tensor,
        proposals: torch.Tensor,
        vlm_hidden_state: Optional[torch.Tensor],
        ego_status_feature: Optional[torch.Tensor],
        eta: Optional[float] = None,
    ) -> torch.Tensor:
        """
        ``log pi(x_{t-1} | x_t)`` per denoising step, summed over poses and coordinates.

        Returns ``[batch, steps, modes]``. This is the only gradient path in Stage 3: the chain is a
        constant, and the network enters through the Gaussian mean (and, at eta>0, only through the
        mean -- sigma is a function of the schedule and eta, not of the network).

        The sigma used here is floored at ``grpo_min_logprob_std``. Without it the last DDIM step,
        whose true variance is ~0, contributes a log-density of order ``-log(1e-10)`` that swamps
        every other step while carrying no information about the policy.
        """
        eta = self._sampling_eta if eta is None else float(eta)
        if eta <= 0.0:
            raise ValueError(
                "chain_logprobs needs eta > 0: at eta=0 each DDIM step is a Dirac delta and the "
                "per-step density is undefined. Set agent.config.ddim_sampling_eta > 0."
            )
        if self.noise_scheduler is None:
            raise RuntimeError("DDIM scheduler is not initialized.")
        # `_ddim_step_stats` reads `scheduler.num_inference_steps` to find the previous timestep, and
        # that attribute only exists once `set_timesteps` has run. Idempotent, so calling it here
        # keeps this method usable without a preceding `sample_chain` on the same module.
        self.noise_scheduler.set_timesteps(self._num_inference_steps, chain.device)
        batch_size = chain.shape[0]
        logprobs: List[torch.Tensor] = []
        for step_idx, timestep_scalar in enumerate(timesteps):
            x_t = chain[:, step_idx]
            x_prev = chain[:, step_idx + 1]
            step_timesteps = timestep_scalar.expand(batch_size).to(chain.device)
            pred_noise = self._run_dit(
                x_t, proposals, step_timesteps, vlm_hidden_state, ego_status_feature
            )
            mean, std = self._ddim_step_stats(x_t, timestep_scalar, pred_noise, eta)
            std = std.clamp_min(self._min_logprob_std)
            logprob = -0.5 * (((x_prev - mean) / std) ** 2) - std.log() - 0.5 * _LOG_TWO_PI
            logprobs.append(logprob.sum(dim=(-2, -1)))
        return torch.stack(logprobs, dim=1)

    def _forward_train_grpo(
        self,
        proposals: torch.Tensor,
        vlm_hidden_state: Optional[torch.Tensor],
        ego_status_feature: Optional[torch.Tensor],
        scenario_tokens: Optional[Any],
    ) -> Dict[str, torch.Tensor]:
        """
        ``K`` on-policy rollouts of the deployment sampler, folded into one pass.

        The group is ``K`` draws of the *same* proposal, not the 64 proposals: those 64 are 64
        conditionings, so ranking them against each other ranks conditionings and no per-draw
        policy gradient can act on it. Ranking one anchor's ``K`` draws is the comparison the
        advantage can express.

        Why one call instead of ``K``. A mode is an independent query row in ``_run_dit`` -- self
        attention spans only the 8 pose tokens and the cross attention context is shared -- so the
        ``K`` draws are just ``K * num_modes`` rows of a single rollout. That keeps the denoising
        loop at ``num_inference_steps`` iterations instead of ``K`` times that.

        In train mode ``_sample_initial_noise`` returns unseeded noise, so the ``K`` draws are i.i.d.
        This is what on-policy needs; the seeded-per-token path is the eval/RWR behaviour.
        """
        batch_size, num_modes = proposals.shape[:2]
        group_size = self._grpo_group_size
        anchors = proposals[:, None].expand(-1, group_size, -1, -1, -1).reshape(
            batch_size, group_size * num_modes, self._num_poses, 3
        )
        try:
            rollout = self.sample_chain(
                anchors, vlm_hidden_state, ego_status_feature, scenario_tokens
            )
        finally:
            # Same AMP weight-cache hazard as `_sample_for_reward`: the fp16 copies autocast made
            # under `no_grad` carry no grad_fn, and the log-prob pass that follows would inherit
            # them and lose the gradient to every nn.Linear in this decoder.
            torch.clear_autocast_cache()
        chain = rollout["chain"]
        chain_len = chain.shape[1]
        return {
            "grpo_group_proposals": rollout["proposals"].reshape(
                batch_size, group_size, num_modes, self._num_poses, 3
            ),
            "grpo_chain": chain.reshape(
                batch_size, chain_len, group_size, num_modes, self._num_poses, 3
            ),
            "grpo_timesteps": rollout["timesteps"],
        }

    def _reference_decoder(self) -> "DiffusionTrajectoryDecoder":
        """
        Frozen copy of this decoder as it was before the first optimizer step, for the BC anchor.

        Built lazily on first use rather than in ``__init__`` because the Stage 2 weights are loaded
        after construction -- a copy taken in ``__init__`` would freeze the random init.

        Held in a list so ``nn.Module.__setattr__`` does not register it as a submodule. Registering
        it would put it in ``parameters()`` (hence the optimizer), in ``state_dict()`` (doubling the
        checkpoint) and in DDP's parameter scan (where its never-used grads would stall the
        allreduce).
        """
        if not self._reference:
            reference = copy.deepcopy(self)
            reference._reference = []
            for parameter in reference.parameters():
                parameter.requires_grad_(False)
            self._reference = [reference]
        return self._reference[0]

    def grpo_bc_logprobs(
        self,
        proposals: torch.Tensor,
        vlm_hidden_state: Optional[torch.Tensor],
        ego_status_feature: Optional[torch.Tensor],
        scenario_tokens: Optional[Any],
    ) -> torch.Tensor:
        """
        ``log pi(teacher chain)`` under the live policy, ``[batch, steps, kept_modes]``.

        The leash on the policy gradient: the teacher is the frozen Stage 2 decoder, and maximizing
        this keeps the live policy from walking off the manifold the reward is only defined on. It is
        the same term recogdrive calls ``bc_loss`` and runs at ``bc_coeff=0.1``.

        Evaluated on a fresh random subset of the modes each step. The anchor is a leash, not the
        objective, and the mean over a random ``bc_num_modes`` of the 64 is an unbiased estimate of
        the mean over all 64 at a fraction of the cost.
        """
        num_modes = proposals.shape[1]
        keep = min(self._grpo_bc_num_modes, num_modes)
        index = torch.randperm(num_modes, device=proposals.device)[:keep]
        anchors = proposals[:, index]
        reference = self._reference_decoder()
        try:
            teacher = reference.sample_chain(
                anchors, vlm_hidden_state, ego_status_feature, scenario_tokens
            )
        finally:
            torch.clear_autocast_cache()
        return self.chain_logprobs(
            teacher["chain"],
            teacher["timesteps"],
            anchors,
            vlm_hidden_state,
            ego_status_feature,
        )

    def grpo_logprobs(
        self,
        chain: torch.Tensor,
        timesteps: torch.Tensor,
        anchors: torch.Tensor,
        vlm_hidden_state: Optional[torch.Tensor],
        ego_status_feature: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        Log-prob of the ``K`` *selected* chains, ``[batch, steps, K]``.

        ``chain`` is ``[batch, steps + 1, K, poses, 3]`` and ``anchors`` ``[batch, K, poses, 3]``,
        already reduced to the one mode the frozen scorer deployed in each draw. Restricting the
        gradient pass to those ``K`` rows rather than all ``K * 64`` is not an approximation: the
        reward is the score of the deployed trajectory, so the other 63 modes of a draw appear in no
        term of the objective.
        """
        return self.chain_logprobs(
            chain, timesteps, anchors, vlm_hidden_state, ego_status_feature
        )

    def _forward_train_flow_matching(
        self,
        proposals: torch.Tensor,
        gt_delta: torch.Tensor,
        gt_trajectory: torch.Tensor,
        vlm_hidden_state: Optional[torch.Tensor],
        ego_status_feature: Optional[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        batch_size = proposals.shape[0]
        target_normed = self._normalize_target(gt_delta)
        t_cont = self._flow_time_sampler.sample(
            batch_size,
            device=proposals.device,
            dtype=target_normed.dtype,
        )
        noise = torch.randn_like(target_normed)
        t_view = t_cont[:, None, None, None]
        x_t = (1.0 - t_view) * noise + t_view * target_normed
        target_velocity = target_normed - noise
        timesteps = self._flow_time_sampler.to_discrete_timesteps(t_cont)
        pred_velocity = self._run_dit(x_t, proposals, timesteps, vlm_hidden_state, ego_status_feature)
        pred_sample_normed = x_t + (1.0 - t_view) * pred_velocity
        decoded_proposals = self._decode_sample(proposals, pred_sample_normed)
        winner_idx = self._compute_winner_idx(proposals, gt_trajectory)
        return {
            "proposals": decoded_proposals,
            "pred_delta_normed": pred_velocity,
            "target_delta_normed": target_velocity,
            "winner_idx": winner_idx,
        }

    def _forward_test_flow_matching(
        self,
        proposals: torch.Tensor,
        vlm_hidden_state: Optional[torch.Tensor],
        ego_status_feature: Optional[torch.Tensor],
        scenario_tokens: Optional[Any],
    ) -> Dict[str, torch.Tensor]:
        batch_size, num_modes = proposals.shape[:2]
        x = self._sample_initial_noise(batch_size, num_modes, proposals, scenario_tokens)
        dt = 1.0 / self._num_inference_steps
        for step_idx in range(self._num_inference_steps):
            t_cont = torch.full((batch_size,), step_idx * dt, device=proposals.device, dtype=proposals.dtype)
            timesteps = self._flow_time_sampler.to_discrete_timesteps(t_cont)
            velocity = self._run_dit(x, proposals, timesteps, vlm_hidden_state, ego_status_feature)
            x = x + dt * velocity
        decoded_proposals = self._decode_sample(proposals, x)
        return {"proposals": decoded_proposals}

    def forward(
        self,
        context_features: Dict[str, torch.Tensor],
        gt_trajectory: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        proposals = context_features["ar_proposals"]
        vlm_hidden_state = context_features.get("vlm_hidden_state")
        ego_status_feature = context_features.get("ego_status_feature")
        scenario_tokens = context_features.get("scenario_token")

        if self.training:
            if self._grpo_enabled:
                rollout = self._forward_train_grpo(
                    proposals, vlm_hidden_state, ego_status_feature, scenario_tokens
                )
                # Draw 0 is an ordinary on-policy draw like every other one -- unlike RWR there is
                # no seeded "deployment" group here, because on-policy sampling requires the draws
                # be i.i.d. It keeps `train/score` reported on a real deployment draw, and carries
                # no gradient: the learning signal is `grpo_logprobs`, computed later on the chain.
                rollout["proposals"] = rollout["grpo_group_proposals"][:, 0]
                # The model needs the anchors to recompute log-probs, and they are the AR proposals
                # this decoder was conditioned on -- already detached by the caller.
                rollout["grpo_anchors"] = proposals
                return rollout
            if self._rwr_enabled:
                sampled = self._sample_for_reward(
                    proposals, vlm_hidden_state, ego_status_feature, scenario_tokens
                )
                return {
                    # Group 0 is the deployment draw, so this stays the proposal set the frozen
                    # scorer selects from and `train/score` stays the deployed metric. It carries
                    # no gradient by construction -- the learning signal is `rwr_per_mode_mse`.
                    "proposals": sampled[:, 0],
                    # All G, because the reward has to be computed on all of them: the loss ranks
                    # a mode's own samples against each other to pick its target.
                    "rwr_group_proposals": sampled,
                    "rwr_per_mode_mse": self._forward_train_rwr(
                        proposals, sampled, vlm_hidden_state, ego_status_feature
                    ),
                }
            if gt_trajectory is None:
                raise ValueError("DiffusionTrajectoryDecoder requires gt_trajectory during training.")
            gt_trajectory = gt_trajectory.to(device=proposals.device, dtype=proposals.dtype)
            gt_delta = gt_trajectory[:, None].expand_as(proposals) - proposals
            if self._diffusion_type == "ddim":
                return self._forward_train_ddim(
                    proposals,
                    gt_delta,
                    gt_trajectory,
                    vlm_hidden_state,
                    ego_status_feature,
                )
            return self._forward_train_flow_matching(
                proposals,
                gt_delta,
                gt_trajectory,
                vlm_hidden_state,
                ego_status_feature,
            )

        if self._diffusion_type == "ddim":
            if self._noise_group_diagnostic >= 2:
                groups = [
                    self._forward_test_ddim(
                        proposals,
                        vlm_hidden_state,
                        ego_status_feature,
                        scenario_tokens,
                        noise_group=group_idx,
                    )["proposals"]
                    for group_idx in range(self._noise_group_diagnostic)
                ]
                return {
                    # Group 0 is the deployment draw, so `score` is unchanged by the diagnostic.
                    "proposals": groups[0],
                    "noise_group_proposals": torch.stack(groups, dim=1),
                }
            return self._forward_test_ddim(
                proposals,
                vlm_hidden_state,
                ego_status_feature,
                scenario_tokens,
            )
        return self._forward_test_flow_matching(
            proposals,
            vlm_hidden_state,
            ego_status_feature,
            scenario_tokens,
        )
