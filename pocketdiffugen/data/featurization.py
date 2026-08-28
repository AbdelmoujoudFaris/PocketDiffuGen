"""Featurization of ligands (RDKit) and protein pockets (Biopython) into the
tensor formats consumed by `PocketEncoder` / `EquivariantDiffusionModel`.

All functions here are pure and dependency-light (RDKit + Biopython + numpy),
so they can be unit-tested without any GPU or external service.
"""
from __future__ import annotations

import numpy as np

ATOM_TYPES: list[str] = ["C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "H"]
RESIDUE_TYPES: list[str] = [
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "UNK",
]

_ATOM_IDX = {a: i for i, a in enumerate(ATOM_TYPES)}
_RES_IDX = {r: i for i, r in enumerate(RESIDUE_TYPES)}


def one_hot(index: int, num_classes: int) -> np.ndarray:
    v = np.zeros(num_classes, dtype=np.float32)
    if 0 <= index < num_classes:
        v[index] = 1.0
    return v


def atom_type_index(symbol: str) -> int:
    return _ATOM_IDX.get(symbol, len(ATOM_TYPES) - 1)


def residue_type_index(resname: str) -> int:
    return _RES_IDX.get(resname.strip().upper(), len(RESIDUE_TYPES) - 1)


def featurize_ligand(mol) -> dict[str, np.ndarray]:
    """Featurize an RDKit Mol (with a 3D conformer) into atom-type one-hots,
    coordinates, and formal charges.

    Returns dict with keys: atom_type (N, |ATOM_TYPES|), coords (N, 3),
    charge (N, 1).
    """

    if mol.GetNumConformers() == 0:
        raise ValueError("Ligand RDKit Mol has no 3D conformer; embed one first.")
    conf = mol.GetConformer()

    n = mol.GetNumAtoms()
    atom_type = np.zeros((n, len(ATOM_TYPES)), dtype=np.float32)
    coords = np.zeros((n, 3), dtype=np.float32)
    charge = np.zeros((n, 1), dtype=np.float32)

    for i, atom in enumerate(mol.GetAtoms()):
        atom_type[i] = one_hot(atom_type_index(atom.GetSymbol()), len(ATOM_TYPES))
        pos = conf.GetAtomPosition(i)
        coords[i] = [pos.x, pos.y, pos.z]
        charge[i, 0] = float(atom.GetFormalCharge())

    return {"atom_type": atom_type, "coords": coords, "charge": charge}


def featurize_pocket(
    residues: list,
    esm_embeddings: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Featurize a list of Biopython `Residue` objects (already filtered to the
    binding pocket, e.g. by `detect_pocket_residues`) into per-atom features.

    esm_embeddings, if given, is a (num_residues, esm_dim) array aligned with
    `residues`, broadcast to every atom of its residue.
    """
    atom_types = []
    residue_types = []
    coords = []
    esm_feats = [] if esm_embeddings is not None else None

    for r_idx, residue in enumerate(residues):
        resname = residue.get_resname()
        res_idx_vec = one_hot(residue_type_index(resname), len(RESIDUE_TYPES))
        for atom in residue:
            element = (atom.element or atom.get_name()[0]).strip().capitalize()
            atom_types.append(one_hot(atom_type_index(element), len(ATOM_TYPES)))
            residue_types.append(res_idx_vec)
            coords.append(np.asarray(atom.get_coord(), dtype=np.float32))
            if esm_feats is not None:
                esm_feats.append(esm_embeddings[r_idx])

    out = {
        "atom_type": np.stack(atom_types).astype(np.float32) if atom_types else np.zeros((0, len(ATOM_TYPES)), np.float32),
        "residue_type": np.stack(residue_types).astype(np.float32) if residue_types else np.zeros((0, len(RESIDUE_TYPES)), np.float32),
        "coords": np.stack(coords).astype(np.float32) if coords else np.zeros((0, 3), np.float32),
    }
    if esm_feats is not None:
        out["esm_embedding"] = np.stack(esm_feats).astype(np.float32) if esm_feats else np.zeros((0, esm_embeddings.shape[1]), np.float32)
    return out


def pad_batch(arrays: list[np.ndarray], max_len: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Pad a list of (N_i, D) arrays to (B, N_max, D) plus a (B, N_max, 1) mask."""
    max_len = max_len or max(a.shape[0] for a in arrays)
    dim = arrays[0].shape[1]
    batch = np.zeros((len(arrays), max_len, dim), dtype=np.float32)
    mask = np.zeros((len(arrays), max_len, 1), dtype=np.float32)
    for i, a in enumerate(arrays):
        n = a.shape[0]
        batch[i, :n] = a
        mask[i, :n, 0] = 1.0
    return batch, mask
