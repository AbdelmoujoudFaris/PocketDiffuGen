import pytest

from pocketdiffugen.utils.chem import load_pocket_from_pdb, mols_from_sdf, mols_to_sdf

_TINY_PDB = """\
ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C
ATOM      2  CA  GLY A   2       3.800   0.000   0.000  1.00  0.00           C
ATOM      3  CA  SER A   3      20.000  20.000  20.000  1.00  0.00           C
HETATM    4  C1  LIG A 101       1.000   1.000   1.000  1.00  0.00           C
END
"""


def test_load_pocket_from_pdb_finds_nearby_residues(tmp_path):
    pdb_path = tmp_path / "tiny.pdb"
    pdb_path.write_text(_TINY_PDB)

    residues = load_pocket_from_pdb(str(pdb_path), ligand_resname="LIG", cutoff=8.0)
    resnames = {r.get_resname() for r in residues}
    assert "ALA" in resnames
    assert "GLY" in resnames
    assert "SER" not in resnames  # far away (20 Å), should be excluded


def test_load_pocket_from_pdb_raises_without_ligand(tmp_path):
    pdb_path = tmp_path / "no_ligand.pdb"
    pdb_path.write_text("\n".join(_TINY_PDB.splitlines()[:2]) + "\nEND\n")
    with pytest.raises(ValueError):
        load_pocket_from_pdb(str(pdb_path))


def test_sdf_round_trip(tmp_path, ethanol_mol, aspirin_mol):
    sdf_path = tmp_path / "mols.sdf"
    mols_to_sdf([ethanol_mol, aspirin_mol], str(sdf_path))
    loaded = mols_from_sdf(str(sdf_path))
    assert len(loaded) == 2
