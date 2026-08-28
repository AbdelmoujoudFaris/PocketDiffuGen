"""PyTorch datasets for structure-conditioned and unconditional pre-training.

These read *preprocessed* examples rather than raw PDB/SDF trees directly, so
that expensive steps (pocket detection, ESM-2 embedding, conformer generation)
happen once in `scripts/preprocess_dataset.py`, not on every epoch.

Expected on-disk layout for `PocketLigandDataset` (produced by preprocessing
CrossDocked2020 or PDBbind):

    processed_dir/
        index.csv                  # columns: id, pocket_npz, ligand_npz, split
        pockets/<id>.npz           # atom_type, residue_type, coords, [esm_embedding]
        ligands/<id>.npz           # atom_type, coords, charge

`ChEMBLDataset` reads a plain CSV of SMILES (column "smiles") for unconditional
pre-training of the ligand denoiser (pocket conditioning replaced by the null
token), embedding 3D conformers with RDKit on the fly.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from pocketdiffugen.data.featurization import featurize_ligand


class PocketLigandDataset(Dataset):
    def __init__(self, processed_dir: str | Path, split: str = "train") -> None:
        self.processed_dir = Path(processed_dir)
        index = pd.read_csv(self.processed_dir / "index.csv")
        self.index = index[index["split"] == split].reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        row = self.index.iloc[idx]
        pocket = np.load(self.processed_dir / row["pocket_npz"])
        ligand = np.load(self.processed_dir / row["ligand_npz"])
        item = {
            "id": row["id"],
            "pocket_atom_type": pocket["atom_type"],
            "pocket_residue_type": pocket["residue_type"],
            "pocket_coords": pocket["coords"],
            "ligand_atom_type": ligand["atom_type"],
            "ligand_coords": ligand["coords"],
            "ligand_charge": ligand["charge"],
        }
        if "esm_embedding" in pocket.files:
            item["pocket_esm_embedding"] = pocket["esm_embedding"]
        return item


class ChEMBLDataset(Dataset):
    """Unconditional pre-training dataset: SMILES -> 3D-embedded ligand features.

    Molecules that fail 3D embedding (RDKit ETKDG) are skipped at load time and
    reported via `self.failed`, rather than crashing the whole run.
    """

    def __init__(self, csv_path: str | Path, smiles_column: str = "smiles", max_molecules: int | None = None) -> None:
        from rdkit import Chem
        from rdkit.Chem import AllChem

        df = pd.read_csv(csv_path)
        smiles_list = df[smiles_column].dropna().tolist()
        if max_molecules is not None:
            smiles_list = smiles_list[:max_molecules]

        self.examples: list[dict[str, np.ndarray]] = []
        self.failed: list[str] = []
        for smi in smiles_list:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                self.failed.append(smi)
                continue
            mol = Chem.AddHs(mol)
            status = AllChem.EmbedMolecule(mol, randomSeed=0xC0FFEE, useRandomCoords=True)
            if status != 0:
                self.failed.append(smi)
                continue
            try:
                AllChem.MMFFOptimizeMolecule(mol)
            except Exception:
                pass
            self.examples.append(featurize_ligand(mol))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        return self.examples[idx]


def collate_pocket_ligand(batch: list[dict], pad_batch_fn=None) -> dict[str, torch.Tensor]:
    """Pad a list of examples from `PocketLigandDataset` into batched tensors."""
    from pocketdiffugen.data.featurization import pad_batch

    ligand_atom_type, ligand_mask = pad_batch([b["ligand_atom_type"] for b in batch])
    ligand_coords, _ = pad_batch([b["ligand_coords"] for b in batch])
    ligand_charge, _ = pad_batch([b["ligand_charge"] for b in batch])

    pocket_atom_type, pocket_mask = pad_batch([b["pocket_atom_type"] for b in batch])
    pocket_residue_type, _ = pad_batch([b["pocket_residue_type"] for b in batch])
    pocket_coords, _ = pad_batch([b["pocket_coords"] for b in batch])

    out = {
        "ligand_atom_type": torch.from_numpy(ligand_atom_type),
        "ligand_coords": torch.from_numpy(ligand_coords),
        "ligand_charge": torch.from_numpy(ligand_charge),
        "ligand_mask": torch.from_numpy(ligand_mask),
        "pocket_atom_type": torch.from_numpy(pocket_atom_type),
        "pocket_residue_type": torch.from_numpy(pocket_residue_type),
        "pocket_coords": torch.from_numpy(pocket_coords),
        "pocket_mask": torch.from_numpy(pocket_mask),
    }
    return out
