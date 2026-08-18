from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from navsim.agents.chainflow_vla.utils import forward_timing, pylogger
from navsim.agents.chainflow_vla.utils.utils import grpo_setting

from navsim.agents.chainflow_vla.layers.transformer import TransformerLayer
from navsim.agents.chainflow_vla.decoders.decoder_traj.ar import AutoregressiveTrajectoryDecoder
from navsim.agents.chainflow_vla.decoders.decoder_traj.dit import DiffusionTrajectoryDecoder


log = pylogger.get_pylogger(__name__)


class TrajectoryDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self._config = config
        self._poses_num = config.num_poses
        self._proposal_num = config.proposal_num
        self._use_diffusion_decoder = bool(getattr(config, "use_diffusion_decoder", False))
        self._rwr_enabled = bool(getattr(config, "rwr_enabled", False))
        grpo_cfg = getattr(config, "grpo", None) or {}
        self._grpo_enabled = bool(grpo_setting(grpo_cfg, "enabled", False))

        self.init_feature = nn.Embedding(config.proposal_num, config.tf_d_model)

        self.trajectory_transformer = TransformerLayer(
            proj_drop=0.1,
            drop_path=0.2,
            config=config,
        )

        self.ar_decoders = nn.ModuleList(
            [AutoregressiveTrajectoryDecoder(config) for _ in range(config.ref_num + 1)]
        )
        self.diffusion_decoder: Optional[DiffusionTrajectoryDecoder]
        if self._use_diffusion_decoder:
            self.diffusion_decoder = DiffusionTrajectoryDecoder(config=config)
        else:
            self.diffusion_decoder = None


    def train(self, mode: bool = True):
        """
        Under reward-weighted regression and under GRPO the AR path stays in eval mode even inside
        training_step. The reward is computed on samples drawn by the deployment sampler, and
        those samples are conditioned on the AR anchors -- with dropout live the anchors move by
        up to 0.05 m, so the objective would improve a distribution that never occurs at
        deployment. The AR path is frozen in these stages regardless, so eval mode costs nothing.
        """
        if not (self._rwr_enabled or self._grpo_enabled):
            return super().train(mode)
        super().train(False)
        self.diffusion_decoder.train(mode)
        self.training = mode
        return self

    def forward(
        self,
        ego_token: torch.Tensor,
        scene_features: torch.Tensor,
        ego_status_last: torch.Tensor,
        vlm_hidden_state: Optional[torch.Tensor] = None,
        scenario_token: Optional[Any] = None,
        targets: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        traj_tokens = ego_token + self.init_feature.weight[None]

        # initial trajectories
        proposals = self.ar_decoders[0](traj_tokens, scene_features, ego_status_last)
        proposal_list = [proposals]

        token_list = self.trajectory_transformer(traj_tokens, scene_features)
        for i in range(self._config.ref_num):
            tokens = token_list[i]
            proposals = self.ar_decoders[i + 1](tokens, scene_features, ego_status_last)
            proposal_list.append(proposals)
        proposals = proposal_list[-1]
        forward_timing.mark("ar_refine")

        if self._use_diffusion_decoder:
            diffusion_aux_list: list = []
            group_proposals = None
            context_features = {
                "ar_proposals": proposals.detach(),
                "vlm_hidden_state": vlm_hidden_state,
                "ego_status_feature": ego_status_last[..., 3:],
                "scenario_token": scenario_token,
            }
            gt_trajectory = (targets or {}).get("trajectory") if self.training else None

            diff_result = self.diffusion_decoder(context_features, gt_trajectory)
            forward_timing.mark("diffusion")
            proposals = diff_result["proposals"]
            # Stage4 only. Not an aux entry: the loss has to hand these to the simulator, which is
            # the one place the reward for a mode's alternative samples can come from.
            group_proposals = diff_result.get("rwr_group_proposals")
            noise_group_proposals = diff_result.get("noise_group_proposals")

            aux_keys = (
                "pred_delta_normed",
                "target_delta_normed",
                "winner_idx",
                "rwr_per_mode_mse",
            )
            # Keyed off what the decoder returned, not off this module's own mode: stage4 keeps
            # the frozen AR path in eval mode while the diffusion decoder trains, so
            # `self.training` is False in a step that does produce a learning signal.
            stage_aux = {k: diff_result[k] for k in aux_keys if k in diff_result}
            if stage_aux:
                diffusion_aux_list.append(stage_aux)

        output = {
            "proposals": proposals,
            "proposal_list": proposal_list,
        }
        if self._use_diffusion_decoder:
            output["diffusion_aux_list"] = diffusion_aux_list
            if group_proposals is not None:
                output["rwr_group_proposals"] = group_proposals
            if noise_group_proposals is not None:
                output["noise_group_proposals"] = noise_group_proposals
            # The GRPO rollout: the K draws' decoded proposals, the whole denoising chain they came
            # from, its timesteps, and the AR anchors they were conditioned on. The model reduces
            # them to the one deployed mode per draw before any gradient is taken.
            for key in ("grpo_group_proposals", "grpo_chain", "grpo_timesteps", "grpo_anchors"):
                if key in diff_result:
                    output[key] = diff_result[key]

        return output

    def grpo_logprobs(self, *args, **kwargs) -> torch.Tensor:
        return self.diffusion_decoder.grpo_logprobs(*args, **kwargs)

    def grpo_bc_logprobs(self, *args, **kwargs) -> torch.Tensor:
        return self.diffusion_decoder.grpo_bc_logprobs(*args, **kwargs)
