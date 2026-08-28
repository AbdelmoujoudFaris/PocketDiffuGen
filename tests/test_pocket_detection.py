import shutil

import numpy as np
import pytest

from pocketdiffugen.data.pocket_detection import detect_pocket_residues, run_fpocket


def test_detect_pocket_residues_from_biopython_structure(tmp_path):
    from Bio.PDB import PDBParser

    pdb_text = (
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  CA  GLY A   2       3.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      3  CA  SER A   3      50.000  50.000  50.000  1.00  0.00           C\n"
        "END\n"
    )
    pdb_path = tmp_path / "s.pdb"
    pdb_path.write_text(pdb_text)
    structure = PDBParser(QUIET=True).get_structure("s", str(pdb_path))

    ligand_coords = np.array([[0.5, 0.0, 0.0]])
    residues = detect_pocket_residues(structure, ligand_coords, cutoff=8.0)
    resnames = {r.get_resname() for r in residues}
    assert resnames == {"ALA", "GLY"}


@pytest.mark.skipif(shutil.which("fpocket") is not None, reason="fpocket is installed on this machine")
def test_run_fpocket_raises_when_not_installed(tmp_path):
    pdb_path = tmp_path / "s.pdb"
    pdb_path.write_text("END\n")
    with pytest.raises(FileNotFoundError):
        run_fpocket(str(pdb_path))
