"""Classifier-free guidance combination rule for the pocket-conditioned denoiser."""
from __future__ import annotations

import torch

from pocketdiffugen.models.equivariant_diffusion import EquivariantDiffusionModel


def classifier_free_guidance(
    model: EquivariantDiffusionModel,
    h_t: torch.Tensor,
    x_t: torch.Tensor,
    charge_t: torch.Tensor,
    t: torch.Tensor,
    ligand_mask: torch.Tensor,
    pocket_h: torch.Tensor,
    pocket_x: torch.Tensor,
    pocket_mask: torch.Tensor,
    guidance_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute eps_guided = (1 + w) * eps_cond - w * eps_uncond.

    `guidance_scale` (w) == 0 recovers plain conditional sampling.
    A single forward pass suffices when w == 0, otherwise two passes are run
    (conditional + unconditional) sharing all other inputs.
    """
    eps_h_cond, eps_x_cond, eps_c_cond = model(
        h_t, x_t, charge_t, t, ligand_mask, pocket_h, pocket_x, pocket_mask, force_uncond=False
    )
    if guidance_scale == 0.0:
        return eps_h_cond, eps_x_cond, eps_c_cond

    eps_h_uncond, eps_x_uncond, eps_c_uncond = model(
        h_t, x_t, charge_t, t, ligand_mask, pocket_h, pocket_x, pocket_mask, force_uncond=True
    )
    w = guidance_scale
    eps_h = (1 + w) * eps_h_cond - w * eps_h_uncond
    eps_x = (1 + w) * eps_x_cond - w * eps_x_uncond
    eps_c = (1 + w) * eps_c_cond - w * eps_c_uncond
    return eps_h, eps_x, eps_c
