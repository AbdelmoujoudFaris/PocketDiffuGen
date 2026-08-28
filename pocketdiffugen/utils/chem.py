"""Small RDKit / Biopython I/O helpers shared across the CLI and scripts."""
from __future__ import annotations

import numpy as np


def mols_from_sdf(path: str) -> list:
    from rdkit import Chem

    supplier = Chem.SDMolSupplier(path, removeHs=False)
    return [m for m in supplier if m is not None]


def mols_to_sdf(mols: list, path: str) -> None:
    from rdkit import Chem

    writer = Chem.SDWriter(path)
    for mol in mols:
        if mol is not None:
            writer.write(mol)
    writer.close()


def load_pocket_from_pdb(pdb_path: str, ligand_resname: str | None = None, cutoff: float = 8.0):
    """Load a PDB structure and return the pocket residues around either a
    named co-crystallized ligand (HETATM group `ligand_resname`) or, if none
    is given, around the geometric centroid of all HETATM records found."""
    from Bio.PDB import PDBParser

    from pocketdiffugen.data.pocket_detection import detect_pocket_residues

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("target", pdb_path)

    ligand_coords = []
    for residue in structure.get_residues():
        is_hetero = residue.id[0] != " "
        if not is_hetero:
            continue
        if ligand_resname and residue.get_resname() != ligand_resname:
            continue
        for atom in residue:
            ligand_coords.append(atom.get_coord())

    if not ligand_coords:
        raise ValueError(
            f"No ligand HETATM records found in {pdb_path}"
            + (f" with resname {ligand_resname}" if ligand_resname else "")
            + ". Provide a co-crystallized reference ligand, or use "
            "`pocketdiffugen.data.pocket_detection.run_fpocket` for ligand-free pocket detection."
        )

    ligand_coords = np.asarray(ligand_coords)
    return detect_pocket_residues(structure, ligand_coords, cutoff=cutoff)
