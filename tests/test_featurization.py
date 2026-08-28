import numpy as np

from pocketdiffugen.data.featurization import (
    ATOM_TYPES,
    atom_type_index,
    featurize_ligand,
    pad_batch,
    residue_type_index,
)


def test_atom_type_index_known_and_unknown():
    assert atom_type_index("C") == ATOM_TYPES.index("C")
    assert atom_type_index("Xx") == len(ATOM_TYPES) - 1  # unknown -> last bucket


def test_residue_type_index_case_insensitive():
    assert residue_type_index("ala") == residue_type_index("ALA")


def test_featurize_ligand_shapes(ethanol_mol):
    feats = featurize_ligand(ethanol_mol)
    n_atoms = ethanol_mol.GetNumAtoms()
    assert feats["atom_type"].shape == (n_atoms, len(ATOM_TYPES))
    assert feats["coords"].shape == (n_atoms, 3)
    assert feats["charge"].shape == (n_atoms, 1)
    # every atom has exactly one atom-type one-hot bit set
    assert np.allclose(feats["atom_type"].sum(axis=1), 1.0)


def test_pad_batch():
    arrays = [np.ones((3, 2)), np.ones((5, 2))]
    batch, mask = pad_batch(arrays)
    assert batch.shape == (2, 5, 2)
    assert mask.shape == (2, 5, 1)
    assert mask[0].sum() == 3
    assert mask[1].sum() == 5
    assert np.allclose(batch[0, 3:], 0.0)
