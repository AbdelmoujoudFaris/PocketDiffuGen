import numpy as np

from pocketdiffugen.data.featurization import RESIDUE_TYPES, featurize_pocket


def _biopython_residues(tmp_path):
    from Bio.PDB import PDBParser

    pdb_text = (
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  CB  ALA A   1       1.500   0.000   0.000  1.00  0.00           C\n"
        "ATOM      3  CA  GLY A   2       3.800   0.000   0.000  1.00  0.00           C\n"
        "END\n"
    )
    path = tmp_path / "s.pdb"
    path.write_text(pdb_text)
    structure = PDBParser(QUIET=True).get_structure("s", str(path))
    return list(structure.get_residues())


def test_featurize_pocket_shapes(tmp_path):
    residues = _biopython_residues(tmp_path)
    feats = featurize_pocket(residues)
    assert feats["atom_type"].shape == (3, 10)  # 3 atoms total (2 in ALA + 1 in GLY)
    assert feats["residue_type"].shape == (3, len(RESIDUE_TYPES))
    assert feats["coords"].shape == (3, 3)


def test_featurize_pocket_with_esm_embeddings(tmp_path):
    residues = _biopython_residues(tmp_path)
    esm = np.random.randn(2, 16).astype(np.float32)  # one row per residue
    feats = featurize_pocket(residues, esm_embeddings=esm)
    assert feats["esm_embedding"].shape == (3, 16)
    # both atoms of residue 0 (ALA) get the same embedding row
    assert np.allclose(feats["esm_embedding"][0], feats["esm_embedding"][1])


def test_featurize_pocket_empty_list():
    feats = featurize_pocket([])
    assert feats["atom_type"].shape == (0, 10)
    assert feats["coords"].shape == (0, 3)
