from time import sleep

import os

import numpy as np
import pytorch_lightning as pl
import torch
from torch import Tensor
from typing import Dict, Tuple, Any, List
from navsim.common.dataclasses import Trajectory
from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import Trajectory
from navsim.agents.chainflow_vla.losses.loss import PER_SAMPLE_LOSS_KEYS

# Directory to append per-scene GRPO reward-std rows to, one file per rank. Unset means no dumping.
# Set it for one epoch to measure which scenes carry gradient, then build a scene_filter yaml with
# tools/build_grpo_active_filter.py.
GRPO_STD_DUMP_ENV = "VAR_GRPO_STD_DUMP"

# Column order of the scorer's six heads, matching `_sub_scores` in run_pdm_score_multi_gpu.py so a
# dumped probability lines up with the simulated truth it is compared against.
SUBSCORE_HEAD_ORDER = (
    "no_at_fault_collisions",
    "drivable_area_compliance",
    "ego_progress",
    "time_to_collision_within_bound",
    "comfort",
    "driving_direction_compliance",
)

def _rowwise_isin(tensor_1: torch.Tensor, target_tensor: torch.Tensor) -> torch.Tensor:
    matches = (tensor_1[:, None] == target_tensor)

    return torch.sum(matches, dim=1, dtype=torch.bool)


class AgentLightningModule(pl.LightningModule):
    """Pytorch lightning wrapper for learnable agent."""

    def __init__(self, agent: AbstractAgent, for_viz = False, dump_proposals = False, dump_ar_proposals = False):
        """
        Initialise the lightning module wrapper.
        :param agent: agent interface in NAVSIM
        :param dump_proposals: additionally return every proposal and its scorer logit per token
        :param dump_ar_proposals: additionally return the pre-diffusion proposals per token
        """
        super().__init__()
        self.agent = agent
        self.checkpoint_file=None
        self.for_viz = for_viz
        self.dump_proposals = dump_proposals
        self.dump_ar_proposals = dump_ar_proposals

    def _step(self, batch: Tuple[Dict[str, Tensor], Dict[str, Tensor]], logging_prefix: str) -> Tensor:
        """
        Propagates the model forward and backwards and computes/logs losses and metrics.
        :param batch: tuple of dictionaries for feature and target tensors (batched)
        :param logging_prefix: prefix where to log step
        :return: scalar loss
        """
        features, targets = batch

        prediction = self.agent.forward(features, targets)
        loss_dict = self.agent.compute_loss(features, targets, prediction)

        if type(loss_dict) is dict:
            per_sample = {key: loss_dict.pop(key) for key in PER_SAMPLE_LOSS_KEYS if key in loss_dict}
            if logging_prefix == "train":
                self._maybe_dump_grpo_std(features, per_sample.get("grpo_reward_std_sample"))
            for key,value in loss_dict.items():
                self.log(f"{logging_prefix}/"+key, value, on_step=True, on_epoch=False, prog_bar=True, sync_dist=True)
            return loss_dict["loss"]
        else:
            return loss_dict

    def _maybe_dump_grpo_std(self, features: Dict[str, Any], reward_std: Any) -> None:
        """
        Record one ``token,reward_std`` row per scene so a later pass can keep only the scenes whose
        group was non-degenerate.

        This has to happen here rather than in the loss because ``compute_loss`` is not given
        ``features``, and the token only lives in ``features["scenario_token"]``. Dumping during a
        real training epoch is also the only faithful instrument: the offline diagnostic samples at
        ``ddim_sampling_eta=0`` while this stage trains at 1.0, and the eta is what sets the spread.
        """
        dump_dir = os.environ.get(GRPO_STD_DUMP_ENV, "")
        if not dump_dir:
            return

        tokens = features.get("scenario_token")
        # Loud rather than empty: the alternative is an epoch of training that silently writes
        # nothing. `CacheOnlyDataset` does not set scenario_token, and GRPO off gives a 0-length std.
        if reward_std is None or tokens is None or len(reward_std) != len(tokens):
            if not getattr(self, "_grpo_std_dump_warned", False):
                self._grpo_std_dump_warned = True
                print(
                    f"WARNING: {GRPO_STD_DUMP_ENV} is set but nothing can be dumped "
                    f"(tokens={None if tokens is None else len(tokens)}, "
                    f"reward_std={None if reward_std is None else len(reward_std)}). "
                    "Needs the GRPO loss enabled and a Dataset that sets scenario_token.",
                    flush=True,
                )
            return

        os.makedirs(dump_dir, exist_ok=True)
        values = reward_std.detach().float().cpu().tolist()
        with open(os.path.join(dump_dir, f"rank{self.global_rank}.csv"), "a") as f:
            for token, std in zip(tokens, values):
                f.write(f"{token},{std:.8g}\n")

    def training_step(self, batch: Tuple[Dict[str, Tensor], Dict[str, Tensor]], batch_idx: int) -> Tensor:
        """
        Step called on training samples
        :param batch: tuple of dictionaries for feature and target tensors (batched)
        :param batch_idx: index of batch (ignored)
        :return: scalar loss
        """
        return self._step(batch, "train")

    def validation_step(self, batch: Tuple[Dict[str, Tensor], Dict[str, Tensor]], batch_idx: int):
        """
        Step called on validation samples
        :param batch: tuple of dictionaries for feature and target tensors (batched)
        :param batch_idx: index of batch (ignored)
        :return: scalar loss
        """
        if 'chainflow_vla' in self.agent.name() or "ChainFlowVLA" in self.agent.name():
            features, targets = batch
            # score,best_score=self.agent.inference(features, targets)
            predictions = self.agent.forward(features, targets)
            all_chosen_trajectories = predictions["trajectory"][:,None]
            all_proposed_trajectories = predictions["proposals"]
            final_score, fake_best_score, proposal_scores, l2, trajectoy_scores = self.agent.compute_score(targets, all_chosen_trajectories)
            _, best_score, all_proposal_scores, _, _ = self.agent.compute_score(targets, all_proposed_trajectories)
            mean_score=proposal_scores.mean()

            logging_prefix="val"
            if "pdm_score" in predictions:
                pdm_score = predictions["pdm_score"]
                best_pred_score_values = pdm_score[torch.arange(len(pdm_score)), torch.argmax(pdm_score, dim=1)]
                score_error = torch.abs(best_pred_score_values - proposal_scores).mean()
                self.log(f"{logging_prefix}/score_error", score_error, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
                
                best_pred_score_index = torch.argmax(pdm_score, dim=1)
                best_real_score_index = torch.argmax(all_proposal_scores, dim=1)
                score_hit_rate = torch.mean(best_pred_score_index == best_real_score_index, dtype=torch.float32)

                best_possible_scores = all_proposal_scores[torch.arange(len(all_proposal_scores)), best_real_score_index]
                best_actual_scores = all_proposal_scores[torch.arange(len(all_proposal_scores)), best_pred_score_index]
                lost_score = torch.mean(best_possible_scores - best_actual_scores)
                self.log(f"{logging_prefix}/score_hit_rate", score_hit_rate, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
                self.log(f"{logging_prefix}/lost_score", lost_score, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)

                top_5_indices_real = torch.topk(all_proposal_scores, k=5, dim=1).indices
                top_5_score_hit_rate = _rowwise_isin(best_pred_score_index, top_5_indices_real).mean(dtype=torch.float32)
                self.log(f"{logging_prefix}/top_5_score_hit_rate", top_5_score_hit_rate, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
            
            self.log(f"{logging_prefix}/score", final_score, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
            self.log(f"{logging_prefix}/best_score", best_score, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
            self.log(f"{logging_prefix}/mean_score", mean_score, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
            self.log(f"{logging_prefix}/l2", l2, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
            collision=trajectoy_scores[:,0].mean()
            self.log(f"{logging_prefix}/collision", collision, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
            drivable_area_compliance=trajectoy_scores[:,1].mean()
            self.log(f"{logging_prefix}/dac", drivable_area_compliance, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
            ego_progress=trajectoy_scores[:,2].mean()
            self.log(f"{logging_prefix}/progress", ego_progress, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
            time_to_collision_within_bound=trajectoy_scores[:,3].mean()
            self.log(f"{logging_prefix}/ttc", time_to_collision_within_bound, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
            comfort=trajectoy_scores[:,4].mean()
            self.log(f"{logging_prefix}/comfort", comfort, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)

            return final_score
        else:
            return self._step(batch, "val")

    def configure_optimizers(self):
        """Inherited, see superclass."""
        self.agent.total_optimizer_steps = self.trainer.estimated_stepping_batches
        return self.agent.get_optimizers()
    
    def predict_step(self, batch: Tuple[Dict[str, Tensor], Dict[str, Tensor]], batch_idx: int):
        """
        Used during the multi-gpu proccessing to parallelize the prediction of trajectories.
        NOTE: requires append_token_to_batch=True in the dataset used to instantiate the trainer.
        """
        return self.predict_step_chainflow_vla(batch, batch_idx)

    def predict_step_chainflow_vla(self, batch: Tuple[Dict[str, Tensor], Dict[str, Tensor], List[str]], batch_idx: int):
        features, targets, tokens = batch
        self.agent.eval()
        with torch.no_grad():
            predictions = self.agent.forward(features, targets)
            poses = predictions["trajectory"]
            if self.for_viz:
                all_proposed_trajectories = predictions["proposal_list"]
                final_trajectories = predictions["proposals"]
                _, _, final_scores, _, _ = self.agent.compute_score(targets, final_trajectories)
                ego_status = features["ego_status"]
            if self.dump_proposals:
                proposals = predictions["proposals"].cpu().numpy()
                proposal_logits = predictions["pdm_score"].cpu().numpy()
                # The six heads separately, not just the scalar they aggregate into. `pdm_score` can
                # rank proposals correctly while any individual head is miscalibrated, so only these
                # answer whether the scorer knows where the obstacles are.
                proposal_subprobs = torch.stack(
                    [predictions["pred_logit"][key].sigmoid() for key in SUBSCORE_HEAD_ORDER],
                    dim=-1,
                ).cpu().numpy()
            if self.dump_ar_proposals:
                # proposal_list[-1] is the exact tensor TrajectoryDecoder detaches and hands to
                # the diffusion decoder, so scoring it isolates what the diffusion delta buys.
                ar_proposals = predictions["proposal_list"][-1].cpu().numpy()
            # Keyed off what the decoder returned rather than a flag of its own: the K draws only
            # exist when agent.config.diffusion_noise_group_diagnostic >= 2, and that same field
            # is what the eval driver reads to decide whether to score them.
            noise_group_proposals = None
            noise_group_logits = None
            if "noise_group_proposals" in predictions:
                noise_group_proposals = predictions["noise_group_proposals"].cpu().numpy()
                noise_group_logits = predictions["noise_group_logits"].cpu().numpy()
        result = {}
        for index, (pose, token) in enumerate(zip(poses.cpu().numpy(), tokens)):
            proposal = Trajectory(pose)
            if self.for_viz:
                proposal_list = [proposal_list[index].cpu().numpy() for proposal_list in all_proposed_trajectories]
                result[token] = {
                    'trajectory': proposal,
                    'all_proposals': proposal_list,
                    'all_proposal_scores': final_scores[index],
                    'high_level_command': ego_status[index]
                }
            else:
                result[token] = {'trajectory': proposal}
            if self.dump_proposals:
                result[token]['proposals'] = proposals[index]
                result[token]['proposal_logits'] = proposal_logits[index]
                result[token]['proposal_subprobs'] = proposal_subprobs[index]
            if self.dump_ar_proposals:
                result[token]['ar_proposals'] = ar_proposals[index]
            if noise_group_proposals is not None:
                result[token]['noise_group_proposals'] = noise_group_proposals[index]
                result[token]['noise_group_logits'] = noise_group_logits[index]
        return result
