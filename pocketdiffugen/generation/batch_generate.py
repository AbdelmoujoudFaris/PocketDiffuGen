"""Decode sampled (atom-type logits, 3D coordinates) tensors into RDKit
molecules, and drive batched pocket-conditioned generation end to end.

Bond perception uses RDKit's `rdDetermineBonds` (distance-and-valence based,
xyz2mol-style), which is deterministic and requires no external services --
appropriate since diffusion models generate atoms + coordinates but not bonds
directly. Molecules that fail to sanitize (physically implausible geometry,
common in early-checkpoint / few-step samples) are returned as `None` rather
than raising, so batch decoding never crashes on a bad sample.
"""
from __future__ import annotations

import logging

import numpy as np
import torch

from pocketdiffugen.data.featurization import ATOM_TYPES
from pocketdiffugen.generation.sampler import DiffusionSampler

logger = logging.getLogger(__name__)


def decode_to_mols(final_h: torch.Tensor, final_x: torch.Tensor, ligand_mask: torch.Tensor):
    """final_h: (B, N, |ATOM_TYPES|) continuous logits from the denoised chain;
    final_x: (B, N, 3); ligand_mask: (B, N, 1). Returns list[RDKit Mol | None]."""
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds

    mols = []
    h = final_h.detach().cpu().numpy()
    x = final_x.detach().cpu().numpy()
    mask = ligand_mask.detach().cpu().numpy()

    for b in range(h.shape[0]):
        n_atoms = int(mask[b, :, 0].sum())
        if n_atoms < 2:
            mols.append(None)
            continue
        atom_symbols = [ATOM_TYPES[i] for i in np.argmax(h[b, :n_atoms], axis=-1)]

        rw = Chem.RWMol()
        conf = Chem.Conformer(n_atoms)
        for i, symbol in enumerate(atom_symbols):
            rw.AddAtom(Chem.Atom(symbol))
            conf.SetAtomPosition(i, tuple(float(v) for v in x[b, i]))
        rw.AddConformer(conf)

        try:
            mol = rw.GetMol()
            rdDetermineBonds.DetermineBonds(mol, charge=0)
            Chem.SanitizeMol(mol)
            mols.append(mol)
        except Exception as exc:  # noqa: BLE001 -- decoding failures are expected & non-fatal
            logger.debug("Failed to decode sample %d: %s", b, exc)
            mols.append(None)

    return mols


def generate_for_pocket(
    sampler: DiffusionSampler,
    pocket_h: torch.Tensor,
    pocket_x: torch.Tensor,
    pocket_mask: torch.Tensor,
    num_molecules: int,
    num_ligand_atoms: int,
) -> list:
    """Generate `num_molecules` candidates for a single (batched-to-1) pocket
    embedding, returning a flat list of RDKit Mol | None."""
    pocket_h = pocket_h.expand(num_molecules, -1, -1)
    pocket_x = pocket_x.expand(num_molecules, -1, -1)
    pocket_mask = pocket_mask.expand(num_molecules, -1, -1)

    with torch.no_grad():
        traj = sampler.sample(
            num_ligand_atoms=num_ligand_atoms,
            pocket_h=pocket_h,
            pocket_x=pocket_x,
            pocket_mask=pocket_mask,
            num_atom_types=sampler.model.num_atom_types,
        )
    ligand_mask = torch.ones(num_molecules, num_ligand_atoms, 1, device=pocket_h.device)
    return decode_to_mols(traj.final_h, traj.final_x, ligand_mask)
