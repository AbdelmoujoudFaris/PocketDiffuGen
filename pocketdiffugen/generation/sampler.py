"""Reverse-diffusion ancestral sampler with classifier-free guidance.

Implements the standard DDPM/"Variational Diffusion Models" posterior in terms
of the cumulative alpha_bar(t) = alpha(t)^2 given directly by our continuous
`DiffusionSchedule`, discretized into `num_steps` steps from t=1 (pure noise)
to t=0 (clean molecule).

For RL fine-tuning (DDPO-style, Black et al. 2023) the sampler records every
intermediate latent state z_t (detached) during the *frozen* rollout. A
separate `score_trajectory` pass later re-evaluates log p_theta(z_{t-1} | z_t)
for each *stored, fixed* transition under the (possibly updated) current model
parameters -- it does not re-simulate the chain, which is what keeps the
score-function / PPO-ratio estimator valid between gradient updates.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from pocketdiffugen.models.equivariant_diffusion import DiffusionSchedule, EquivariantDiffusionModel
from pocketdiffugen.models.guidance import classifier_free_guidance


@dataclass
class SamplingTrajectory:
    final_h: torch.Tensor
    final_x: torch.Tensor
    final_c: torch.Tensor
    states_h: list[torch.Tensor]  # length T+1, detached, states_h[0] is pure noise
    states_x: list[torch.Tensor]
    states_c: list[torch.Tensor]
    ts: torch.Tensor  # (T+1,)
    log_probs: list[torch.Tensor] = field(default_factory=list)  # from the frozen rollout itself

    def total_log_prob(self) -> torch.Tensor:
        if not self.log_probs:
            return torch.zeros(self.final_h.shape[0], device=self.final_h.device)
        return torch.stack(self.log_probs, dim=0).sum(dim=0)


def _gaussian_log_prob(sample: torch.Tensor, mean: torch.Tensor, var: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    var = var.clamp(min=1e-8)
    log_prob = -0.5 * (((sample - mean) ** 2) / var + torch.log(2 * torch.pi * var))
    log_prob = log_prob * mask
    return log_prob.flatten(1).sum(dim=1)


class DiffusionSampler:
    def __init__(
        self,
        model: EquivariantDiffusionModel,
        schedule: DiffusionSchedule,
        num_steps: int = 200,
        guidance_scale: float = 1.0,
    ) -> None:
        self.model = model
        self.schedule = schedule
        self.num_steps = num_steps
        self.guidance_scale = guidance_scale

    def _posterior(self, z_t: torch.Tensor, eps: torch.Tensor, t_cur: torch.Tensor, t_next: torch.Tensor):
        alpha_bar_t, _ = self.schedule.alpha_sigma(t_cur)
        alpha_bar_next, _ = self.schedule.alpha_sigma(t_next)
        shape = [-1] + [1] * (z_t.dim() - 1)
        alpha_bar_t = (alpha_bar_t ** 2).view(*shape)
        alpha_bar_next = (alpha_bar_next ** 2).view(*shape)

        x0_pred = (z_t - (1 - alpha_bar_t).sqrt() * eps) / alpha_bar_t.sqrt().clamp(min=1e-6)
        beta_t = (1 - alpha_bar_t / alpha_bar_next.clamp(min=1e-6)).clamp(min=0.0, max=0.999)

        post_mean = (
            alpha_bar_next.sqrt() * beta_t / (1 - alpha_bar_t).clamp(min=1e-6) * x0_pred
            + (1 - beta_t).sqrt() * (1 - alpha_bar_next) / (1 - alpha_bar_t).clamp(min=1e-6) * z_t
        )
        post_var = beta_t * (1 - alpha_bar_next) / (1 - alpha_bar_t).clamp(min=1e-6)
        return post_mean, post_var

    @torch.no_grad()
    def sample(
        self,
        num_ligand_atoms: int,
        pocket_h: torch.Tensor,
        pocket_x: torch.Tensor,
        pocket_mask: torch.Tensor,
        num_atom_types: int,
        record_logprob: bool = False,
        record_states: bool = False,
        generator: torch.Generator | None = None,
    ) -> SamplingTrajectory:
        """Frozen rollout under the current policy (always no-grad: this is
        sampling, not the differentiable re-scoring pass used for RL updates)."""
        B = pocket_h.shape[0]
        device = pocket_h.device
        ligand_mask = torch.ones(B, num_ligand_atoms, 1, device=device)

        h_t = torch.randn(B, num_ligand_atoms, num_atom_types, device=device, generator=generator)
        x_t = torch.randn(B, num_ligand_atoms, 3, device=device, generator=generator)
        c_t = torch.randn(B, num_ligand_atoms, 1, device=device, generator=generator)

        ts = torch.linspace(1.0, 1e-4, self.num_steps + 1, device=device)
        log_probs = []
        states_h, states_x, states_c = [h_t.clone()], [x_t.clone()], [c_t.clone()]

        for i in range(self.num_steps):
            t_cur, t_next = ts[i].expand(B), ts[i + 1].expand(B)
            eps_h, eps_x, eps_c = classifier_free_guidance(
                self.model, h_t, x_t, c_t, t_cur, ligand_mask, pocket_h, pocket_x, pocket_mask,
                guidance_scale=self.guidance_scale,
            )
            is_last = i == self.num_steps - 1
            for channel, z_t, eps in (("h", h_t, eps_h), ("x", x_t, eps_x), ("c", c_t, eps_c)):
                post_mean, post_var = self._posterior(z_t, eps, t_cur, t_next)
                noise = torch.zeros_like(z_t) if is_last else torch.randn(z_t.shape, device=device, generator=generator)
                z_next = (post_mean + post_var.sqrt() * noise) * ligand_mask

                if record_logprob:
                    log_probs.append(_gaussian_log_prob(z_next, post_mean, post_var, ligand_mask.expand_as(z_next)))

                if channel == "h":
                    h_t = z_next
                elif channel == "x":
                    x_t = z_next
                else:
                    c_t = z_next

            if record_states:
                states_h.append(h_t.clone())
                states_x.append(x_t.clone())
                states_c.append(c_t.clone())

        return SamplingTrajectory(
            final_h=h_t, final_x=x_t, final_c=c_t,
            states_h=states_h, states_x=states_x, states_c=states_c,
            ts=ts, log_probs=log_probs,
        )

    def score_trajectory(
        self,
        traj: SamplingTrajectory,
        pocket_h: torch.Tensor,
        pocket_x: torch.Tensor,
        pocket_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Differentiable re-scoring: for each *fixed* (z_t -> z_{t-1}) pair
        recorded during a frozen rollout (`record_states=True`), recompute
        log p_theta(z_{t-1} | z_t) under the current model parameters. Sums
        log-probs over all steps and channels. Requires the model to be in a
        mode where gradients are being tracked (no `torch.no_grad()` context)."""
        if len(traj.states_h) < 2:
            raise ValueError("Trajectory has no recorded intermediate states; sample with record_states=True.")

        B = pocket_h.shape[0]
        device = pocket_h.device
        num_ligand_atoms = traj.states_h[0].shape[1]
        ligand_mask = torch.ones(B, num_ligand_atoms, 1, device=device)

        total_log_prob = torch.zeros(B, device=device)
        num_steps = len(traj.states_h) - 1
        for i in range(num_steps):
            t_cur = traj.ts[i].expand(B)
            t_next = traj.ts[i + 1].expand(B)
            h_t, x_t, c_t = traj.states_h[i], traj.states_x[i], traj.states_c[i]
            h_next, x_next, c_next = traj.states_h[i + 1], traj.states_x[i + 1], traj.states_c[i + 1]

            eps_h, eps_x, eps_c = classifier_free_guidance(
                self.model, h_t, x_t, c_t, t_cur, ligand_mask, pocket_h, pocket_x, pocket_mask,
                guidance_scale=self.guidance_scale,
            )
            for z_t, eps, z_next in ((h_t, eps_h, h_next), (x_t, eps_x, x_next), (c_t, eps_c, c_next)):
                post_mean, post_var = self._posterior(z_t, eps, t_cur, t_next)
                total_log_prob = total_log_prob + _gaussian_log_prob(
                    z_next, post_mean, post_var, ligand_mask.expand_as(z_next)
                )
        return total_log_prob
