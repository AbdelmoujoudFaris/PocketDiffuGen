import numpy as np
import pandas as pd

from pocketdiffugen.data.datasets import PocketLigandDataset, collate_pocket_ligand


def _write_synthetic_processed_dir(root, n=3):
    (root / "pockets").mkdir(parents=True)
    (root / "ligands").mkdir(parents=True)
    rows = []
    for i in range(n):
        pocket = {
            "atom_type": np.eye(4, dtype=np.float32)[np.random.randint(0, 4, 5)],
            "residue_type": np.eye(3, dtype=np.float32)[np.random.randint(0, 3, 5)],
            "coords": np.random.randn(5, 3).astype(np.float32),
        }
        ligand = {
            "atom_type": np.eye(4, dtype=np.float32)[np.random.randint(0, 4, 3)],
            "coords": np.random.randn(3, 3).astype(np.float32),
            "charge": np.zeros((3, 1), dtype=np.float32),
        }
        np.savez(root / "pockets" / f"c{i}.npz", **pocket)
        np.savez(root / "ligands" / f"c{i}.npz", **ligand)
        rows.append({"id": f"c{i}", "pocket_npz": f"pockets/c{i}.npz", "ligand_npz": f"ligands/c{i}.npz", "split": "train" if i < 2 else "val"})
    pd.DataFrame(rows).to_csv(root / "index.csv", index=False)


def test_pocket_ligand_dataset_and_collate(tmp_path):
    _write_synthetic_processed_dir(tmp_path)
    train_ds = PocketLigandDataset(tmp_path, split="train")
    val_ds = PocketLigandDataset(tmp_path, split="val")
    assert len(train_ds) == 2
    assert len(val_ds) == 1

    batch = [train_ds[0], train_ds[1]]
    collated = collate_pocket_ligand(batch)
    assert collated["ligand_atom_type"].shape[0] == 2
    assert collated["pocket_mask"].shape[-1] == 1
