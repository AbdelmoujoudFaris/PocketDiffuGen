"""Data augmentation for pocket-ligand training pairs: random rigid transforms
(rotation + translation) applied jointly to pocket and ligand coordinates
(preserving their relative geometry, since the model must be trained to be
equivariant/robust across arbitrary global frames), plus coordinate noise
injection as a regularizer.
"""
from __future__ import annotations

import numpy as np


def _random_rotation_matrix(rng: np.random.Generator) -> np.ndarray:
    """Uniformly random rotation matrix via QR decomposition of a Gaussian matrix."""
    a = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(a)
    d = np.sign(np.diag(r))
    d[d == 0] = 1.0
    q = q * d
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def random_rigid_augmentation(
    pocket_coords: np.ndarray,
    ligand_coords: np.ndarray,
    translation_scale: float = 5.0,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the same random rotation + translation to pocket and ligand coords,
    centered on the ligand's centroid, so the relative pocket-ligand geometry
    (what the model must actually learn) is unchanged.
    """
    rng = np.random.default_rng(seed)
    R = _random_rotation_matrix(rng)
    t = rng.normal(scale=translation_scale, size=3).astype(np.float32)

    centroid = ligand_coords.mean(axis=0, keepdims=True)
    pocket_out = (pocket_coords - centroid) @ R.T + centroid + t
    ligand_out = (ligand_coords - centroid) @ R.T + centroid + t
    return pocket_out.astype(np.float32), ligand_out.astype(np.float32)


def add_coordinate_noise(coords: np.ndarray, sigma: float = 0.1, seed: int | None = None) -> np.ndarray:
    """Add small isotropic Gaussian noise to coordinates (data augmentation,
    distinct from the diffusion process's own noise schedule)."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(scale=sigma, size=coords.shape).astype(np.float32)
    return coords + noise
