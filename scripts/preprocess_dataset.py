"""Preprocess a raw structure-conditioned dataset (CrossDocked2020- or
PDBbind-style: one receptor PDB + one ligand SDF per complex) into the
`processed_dir/{index.csv, pockets/*.npz, ligands/*.npz}` layout expected by
`pocketdiffugen.data.datasets.PocketLigandDataset`.

Expected raw layout (adapt `iter_complexes` below to your actual download's
directory structure -- CrossDocked2020 and PDBbind each ship with their own
conventions that changed across releases):

    raw_dir/
        <complex_id>/
            receptor.pdb
            ligand.sdf

Usage:
    python scripts/preprocess_dataset.py --raw-dir data/raw/crossdocked2020 \\
        --out-dir data/processed/crossdocked2020 --val-fraction 0.1
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from pocketdiffugen.data.featurization import featurize_ligand, featurize_pocket

logger = logging.getLogger(__name__)


def iter_complexes(raw_dir: Path):
    for complex_dir in sorted(raw_dir.iterdir()):
        receptor = complex_dir / "receptor.pdb"
        ligand = complex_dir / "ligand.sdf"
        if receptor.exists() and ligand.exists():
            yield complex_dir.name, receptor, ligand


def process_complex(complex_id: str, receptor_pdb: Path, ligand_sdf: Path, out_dir: Path, pocket_cutoff: float) -> bool:
    from rdkit import Chem

    supplier = Chem.SDMolSupplier(str(ligand_sdf), removeHs=False)
    ligand_mol = next((m for m in supplier if m is not None), None)
    if ligand_mol is None:
        logger.warning("Skipping %s: could not parse ligand SDF.", complex_id)
        return False

    ligand_coords = ligand_mol.GetConformer().GetPositions()
    try:
        from Bio.PDB import PDBParser

        from pocketdiffugen.data.pocket_detection import detect_pocket_residues

        structure = PDBParser(QUIET=True).get_structure(complex_id, str(receptor_pdb))
        residues = detect_pocket_residues(structure, np.asarray(ligand_coords), cutoff=pocket_cutoff)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Skipping %s: pocket detection failed (%s).", complex_id, exc)
        return False

    if not residues:
        logger.warning("Skipping %s: no pocket residues found within %.1f Å.", complex_id, pocket_cutoff)
        return False

    pocket_feats = featurize_pocket(residues)
    ligand_feats = featurize_ligand(ligand_mol)

    np.savez(out_dir / "pockets" / f"{complex_id}.npz", **pocket_feats)
    np.savez(out_dir / "ligands" / f"{complex_id}.npz", **ligand_feats)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--pocket-cutoff", type=float, default=8.0)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    (out_dir / "pockets").mkdir(parents=True, exist_ok=True)
    (out_dir / "ligands").mkdir(parents=True, exist_ok=True)

    rows = []
    for complex_id, receptor, ligand in iter_complexes(raw_dir):
        ok = process_complex(complex_id, receptor, ligand, out_dir, args.pocket_cutoff)
        if ok:
            rows.append({"id": complex_id, "pocket_npz": f"pockets/{complex_id}.npz", "ligand_npz": f"ligands/{complex_id}.npz"})

    if not rows:
        raise RuntimeError(f"No complexes were successfully processed from {raw_dir}.")

    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(rows))
    n_val = int(len(rows) * args.val_fraction)
    n_test = int(len(rows) * args.test_fraction)
    split = np.array(["train"] * len(rows), dtype=object)
    split[order[:n_val]] = "val"
    split[order[n_val : n_val + n_test]] = "test"

    df = pd.DataFrame(rows)
    df["split"] = split
    df.to_csv(out_dir / "index.csv", index=False)
    logger.info("Processed %d complexes -> %s (train=%d val=%d test=%d)", len(df), out_dir, (split == "train").sum(), n_val, n_test)


if __name__ == "__main__":
    main()
