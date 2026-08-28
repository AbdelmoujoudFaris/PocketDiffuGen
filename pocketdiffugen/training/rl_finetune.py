"""REINFORCE (score-function) RL fine-tuning of the pre-trained diffusion model
against the composite multi-objective reward, in the style of DDPO
(Black et al., "Training Diffusion Models with Reinforcement Learning", 2023):
the full reverse-diffusion sampling chain is treated as a policy trajectory,
and every step's Gaussian transition contributes a log-probability term.

Gradient estimator (per batch element):
    grad J = (R - b) * grad_theta [ sum_t log p_theta(z_{t-1} | z_t) ]

where `b` is a running-mean baseline (variance reduction) and `R` is the
scalar composite reward of the decoded molecule. A PPO-style clipped surrogate
is also provided (`ppo_clip_ratio`) for more stable multi-epoch updates over
the same batch of trajectories, matching DDPO's recommended practice.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import torch

from pocketdiffugen.generation.sampler import DiffusionSampler
from pocketdiffugen.training.reward import CompositeReward

logger = logging.getLogger(__name__)


@dataclass
class RLFineTuneConfig:
    lr: float = 1e-6
    num_iterations: int = 1000
    batch_size: int = 16
    num_ligand_atoms: int = 30
    baseline_momentum: float = 0.9
    ppo_clip_ratio: float | None = 0.2  # None disables clipping (plain REINFORCE)
    ppo_epochs_per_batch: int = 1
    grad_clip: float = 1.0


class ReinforceFineTuner:
    def __init__(
        self,
        sampler: DiffusionSampler,
        reward_fn: CompositeReward,
        decode_fn,
        config: RLFineTuneConfig,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ) -> None:
        """`decode_fn(final_h, final_x, mask) -> list[RDKit Mol | None]` turns
        sampled atom-type logits + coordinates into RDKit molecules (see
        `pocketdiffugen.generation.batch_generate.decode_to_mols`)."""
        self.sampler = sampler
        self.reward_fn = reward_fn
        self.decode_fn = decode_fn
        self.config = config
        self.device = device
        self.optimizer = torch.optim.Adam(self.sampler.model.parameters(), lr=config.lr)
        self._baseline = 0.0

    def _rollout(self, pocket_h, pocket_x, pocket_mask, pocket_pdb_path: str | None):
        traj = self.sampler.sample(
            num_ligand_atoms=self.config.num_ligand_atoms,
            pocket_h=pocket_h,
            pocket_x=pocket_x,
            pocket_mask=pocket_mask,
            num_atom_types=self.sampler.model.num_atom_types,
            record_logprob=True,
            record_states=True,
        )
        ligand_mask = torch.ones(pocket_h.shape[0], self.config.num_ligand_atoms, 1, device=self.device)
        mols = self.decode_fn(traj.final_h, traj.final_x, ligand_mask)
        reward_components = self.reward_fn(mols, pocket_pdb_path)
        rewards = torch.tensor(reward_components["total"], device=self.device, dtype=torch.float32)
        return traj, rewards, reward_components

    def step(self, pocket_h, pocket_x, pocket_mask, pocket_pdb_path: str | None = None) -> dict:
        # 1) Frozen rollout under the current policy (no grad) -- this fixes the
        #    exact latent trajectory z_T, ..., z_0 and its decoded reward.
        traj, rewards, reward_components = self._rollout(pocket_h, pocket_x, pocket_mask, pocket_pdb_path)
        old_log_prob = traj.total_log_prob().detach()

        advantage = rewards - self._baseline
        self._baseline = (
            self.config.baseline_momentum * self._baseline
            + (1 - self.config.baseline_momentum) * rewards.mean().item()
        )

        # 2) Re-score the *same fixed trajectory* under the (updating) current
        #    parameters -- DDPO-style -- rather than resampling a fresh,
        #    independent trajectory, which would invalidate the PPO ratio.
        self.sampler.model.train()
        losses = []
        for _ in range(self.config.ppo_epochs_per_batch):
            new_log_prob = self.sampler.score_trajectory(traj, pocket_h, pocket_x, pocket_mask)

            if self.config.ppo_clip_ratio is not None:
                ratio = torch.exp(new_log_prob - old_log_prob)
                clipped = torch.clamp(ratio, 1 - self.config.ppo_clip_ratio, 1 + self.config.ppo_clip_ratio)
                surrogate = -torch.min(ratio * advantage, clipped * advantage).mean()
            else:
                surrogate = -(new_log_prob * advantage).mean()

            self.optimizer.zero_grad()
            surrogate.backward()
            torch.nn.utils.clip_grad_norm_(self.sampler.model.parameters(), self.config.grad_clip)
            self.optimizer.step()
            losses.append(float(surrogate.item()))

        return {
            "mean_reward": float(rewards.mean().item()),
            "baseline": self._baseline,
            "surrogate_loss": sum(losses) / len(losses),
            "reward_components": {k: float(v.mean()) for k, v in reward_components.items()},
        }

    def fit(self, pocket_batches) -> None:
        """`pocket_batches` yields (pocket_h, pocket_x, pocket_mask, pocket_pdb_path)
        tuples, e.g. repeatedly sampling one fixed target pocket for
        target-specific fine-tuning."""
        for it in range(self.config.num_iterations):
            pocket_h, pocket_x, pocket_mask, pdb_path = next(pocket_batches)
            stats = self.step(pocket_h, pocket_x, pocket_mask, pdb_path)
            if it % 10 == 0:
                logger.info("rl_iter=%d mean_reward=%.4f baseline=%.4f", it, stats["mean_reward"], stats["baseline"])
