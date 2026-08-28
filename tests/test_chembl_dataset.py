import pandas as pd

from pocketdiffugen.data.datasets import ChEMBLDataset


def test_chembl_dataset_embeds_valid_and_skips_invalid(tmp_path):
    csv_path = tmp_path / "smiles.csv"
    pd.DataFrame({"smiles": ["CCO", "not_a_smiles", "c1ccccc1"]}).to_csv(csv_path, index=False)

    ds = ChEMBLDataset(csv_path)
    assert len(ds) == 2  # "not_a_smiles" fails to parse
    assert "not_a_smiles" in ds.failed

    example = ds[0]
    assert example["coords"].shape[1] == 3
    assert example["atom_type"].shape[0] == example["coords"].shape[0]


def test_chembl_dataset_respects_max_molecules(tmp_path):
    csv_path = tmp_path / "smiles.csv"
    pd.DataFrame({"smiles": ["CCO", "CCN", "CCC"]}).to_csv(csv_path, index=False)
    ds = ChEMBLDataset(csv_path, max_molecules=2)
    assert len(ds) <= 2
