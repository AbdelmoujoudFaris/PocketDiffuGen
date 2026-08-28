"""3D pocket-conditioned equivariant diffusion model (EDM-style, Hoogeboom et al. 2022 /
DiffSBDD-style pocket conditioning).

Two coupled continuous-time diffusion processes:
  - coordinates x  (R^3 per atom)   -- equivariant Gaussian diffusion
  - atom-type features h (R^{K})    -- Gaussian diffusion in a "one-hot" relaxation
    (categories are represented as (roughly) one-hot vectors perturbed with Gaussian
    noise; at sampling time the final step is discretised by argmax).

Both share a single continuous noise schedule gamma(t) (variance-preserving):
    alpha_t = sigmoid(-gamma(t))**0.5,  sigma_t = sigmoid(gamma(t))**0.5

The pocket is encoded once (see `PocketEncoder`) into per-atom context embeddings
and *fixed* 3D coordinates. The denoiser is a single EGNN run over the union graph
of {noisy ligand atoms} u {pocket context atoms}, where pocket node features/coords
are never updated -- they only pass equivariant messages into the ligand atoms.
This keeps the whole model E(3)-equivariant with respect to a rigid transform of
the pocket + ligand system, matching the pocket's own reference frame.

Classifier-free guidance: during training, the pocket conditioning is replaced by a
learned "null" pocket token with probability `cond_dropout`. At sampling time the
score is combined as:
    eps_guided = (1 + w) * eps_cond - w * eps_uncond
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from pocketdiffugen.models.egnn import EGNN


@dataclass
class DiffusionSchedule:
    """Continuous-time variance-preserving cosine noise schedule."""

    s: float = 0.008
    clip_min: float = 1e-9

    def gamma(self, t: torch.Tensor) -> torch.Tensor:
        # cosine schedule mapped to log-SNR gamma(t); t in [0, 1]
        f_t = torch.cos((t + self.s) / (1 + self.s) * math.pi / 2) ** 2
        f_0 = math.cos(self.s / (1 + self.s) * math.pi / 2) ** 2
        alpha2 = (f_t / f_0).clamp(min=self.clip_min, max=1.0 - self.clip_min)
        return torch.log((1 - alpha2) / alpha2)

    def alpha_sigma(self, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gamma_t = self.gamma(t)
        alpha_t = torch.sigmoid(-gamma_t).sqrt()
        sigma_t = torch.sigmoid(gamma_t).sqrt()
        return alpha_t, sigma_t

    def q_sample(
        self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor
    ) -> torch.Tensor:
        """x0: (B, N, D); t: (B,); noise ~ N(0, I) same shape as x0."""
        alpha_t, sigma_t = self.alpha_sigma(t)
        alpha_t = alpha_t.view(-1, *([1] * (x0.dim() - 1)))
        sigma_t = sigma_t.view(-1, *([1] * (x0.dim() - 1)))
        return alpha_t * x0 + sigma_t * noise


class TimestepEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.mlp(t.view(-1, 1))


class EquivariantDiffusionModel(nn.Module):
    """Denoiser epsilon_theta(z_t, t, pocket) predicting (eps_h, eps_x) for ligand atoms."""

    def __init__(
        self,
        num_atom_types: int,
        pocket_context_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 8,
        cond_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_atom_types = num_atom_types
        self.cond_dropout = cond_dropout
        self.time_embed = TimestepEmbedding(hidden_dim)

        # ligand node input: noisy one-hot atom type + charge scalar
        self.ligand_in_dim = num_atom_types + 1
        self.pocket_in_dim = pocket_context_dim

        self.null_pocket_token = nn.Parameter(torch.randn(pocket_context_dim) * 0.02)

        self.time_proj = nn.Linear(hidden_dim, hidden_dim)
        self.ligand_proj = nn.Linear(self.ligand_in_dim, hidden_dim)
        self.pocket_proj = nn.Linear(self.pocket_in_dim, hidden_dim)

        self.egnn = EGNN(
            in_node_dim=hidden_dim,
            hidden_dim=hidden_dim,
            out_node_dim=hidden_dim,
            num_layers=num_layers,
        )
        self.eps_h_head = nn.Linear(hidden_dim, num_atom_types)
        self.eps_x_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))
        self.eps_charge_head = nn.Linear(hidden_dim, 1)

    def _drop_pocket(self, h_pocket: torch.Tensor, force_uncond: bool) -> torch.Tensor:
        B = h_pocket.shape[0]
        if force_uncond:
            mask = torch.ones(B, device=h_pocket.device)
        elif self.training:
            mask = (torch.rand(B, device=h_pocket.device) < self.cond_dropout).float()
        else:
            mask = torch.zeros(B, device=h_pocket.device)
        mask = mask.view(B, 1, 1)
        null = self.null_pocket_token.view(1, 1, -1)
        return h_pocket * (1 - mask) + null * mask

    def forward(
        self,
        h_t: torch.Tensor,           # (B, Nl, num_atom_types) noisy one-hot-ish
        x_t: torch.Tensor,           # (B, Nl, 3) noisy coordinates
        charge_t: torch.Tensor,      # (B, Nl, 1) noisy formal-charge scalar
        t: torch.Tensor,             # (B,) diffusion time in [0, 1]
        ligand_mask: torch.Tensor,   # (B, Nl, 1)
        pocket_h: torch.Tensor,      # (B, Np, pocket_context_dim) from PocketEncoder
        pocket_x: torch.Tensor,      # (B, Np, 3) fixed pocket coordinates
        pocket_mask: torch.Tensor,   # (B, Np, 1)
        force_uncond: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _B, Nl, _ = h_t.shape
        Np = pocket_h.shape[1]

        pocket_h = self._drop_pocket(pocket_h, force_uncond)

        t_emb = self.time_proj(self.time_embed(t)).unsqueeze(1)  # (B, 1, hidden)

        h_lig = self.ligand_proj(torch.cat([h_t, charge_t], dim=-1)) + t_emb
        h_poc = self.pocket_proj(pocket_h) + t_emb

        h_joint = torch.cat([h_lig, h_poc], dim=1)
        x_joint = torch.cat([x_t, pocket_x], dim=1)
        node_mask = torch.cat([ligand_mask, pocket_mask], dim=1)

        # fully-connected ligand<->ligand and ligand<->pocket edges; pocket<->pocket
        # edges are included too (cheap, and gives pocket atoms local context).
        pair = node_mask @ node_mask.transpose(1, 2)
        eye = torch.eye(Nl + Np, device=h_t.device).unsqueeze(0)
        edge_mask = (pair * (1 - eye)).unsqueeze(-1)

        h_out, x_out = self.egnn(h_joint, x_joint, node_mask, edge_mask)

        h_lig_out = h_out[:, :Nl]
        x_lig_out = x_out[:, :Nl]

        eps_h = self.eps_h_head(h_lig_out) * ligand_mask
        eps_x = (x_lig_out - x_t) * ligand_mask  # residual: predicted noise on coords
        eps_charge = self.eps_charge_head(h_lig_out) * ligand_mask
        return eps_h, eps_x, eps_charge

    def loss(
        self,
        schedule: DiffusionSchedule,
        h0: torch.Tensor,
        x0: torch.Tensor,
        charge0: torch.Tensor,
        ligand_mask: torch.Tensor,
        pocket_h: torch.Tensor,
        pocket_x: torch.Tensor,
        pocket_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Simple noise-prediction (epsilon) loss, EDM/DDPM-style, summed over
        coordinate and atom-type channels and masked to real atoms."""
        B = h0.shape[0]
        device = h0.device
        t = torch.rand(B, device=device).clamp(1e-4, 1 - 1e-4)

        eps_h = torch.randn_like(h0) * ligand_mask
        eps_x = torch.randn_like(x0) * ligand_mask
        eps_c = torch.randn_like(charge0) * ligand_mask

        h_t = schedule.q_sample(h0, t, eps_h)
        x_t = schedule.q_sample(x0, t, eps_x)
        charge_t = schedule.q_sample(charge0, t, eps_c)

        pred_eps_h, pred_eps_x, pred_eps_c = self.forward(
            h_t, x_t, charge_t, t, ligand_mask, pocket_h, pocket_x, pocket_mask
        )

        n_atoms = ligand_mask.sum().clamp(min=1.0)
        loss_h = ((pred_eps_h - eps_h) ** 2 * ligand_mask).sum() / n_atoms
        loss_x = ((pred_eps_x - eps_x) ** 2 * ligand_mask).sum() / n_atoms
        loss_c = ((pred_eps_c - eps_c) ** 2 * ligand_mask).sum() / n_atoms
        return loss_h + loss_x + loss_c
