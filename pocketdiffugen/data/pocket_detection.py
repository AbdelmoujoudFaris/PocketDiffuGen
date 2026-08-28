"""Binding-pocket detection.

Two backends:
  - `detect_pocket_residues`: a dependency-light geometric fallback -- residues
    within `cutoff` angstroms of a reference ligand (or a given point) are kept.
    This always works (Biopython only) and is what unit tests exercise.
  - `run_fpocket`: an optional wrapper around the external `fpocket` binary for
    ligand-free pocket detection on apo structures. Requires fpocket to be
    installed and on PATH; raises a clear error otherwise rather than silently
    falling back, so callers know whether they got a real fpocket result.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def detect_pocket_residues(structure, ligand_coords: np.ndarray, cutoff: float = 8.0) -> list:
    """Return Biopython Residue objects with any atom within `cutoff` Å of any
    ligand atom. `structure` is a Biopython Structure/Model/Chain iterable of
    residues.
    """
    pocket_residues = []
    for residue in structure.get_residues():
        if residue.get_resname() in ("HOH", "WAT"):
            continue
        for atom in residue:
            dists = np.linalg.norm(ligand_coords - np.asarray(atom.get_coord()), axis=1)
            if dists.min() <= cutoff:
                pocket_residues.append(residue)
                break
    return pocket_residues


def run_fpocket(pdb_path: str) -> Path:
    """Run the external `fpocket` tool on a PDB file and return the output
    directory (`<name>_out/`) containing the predicted pockets.

    Raises FileNotFoundError if the `fpocket` binary is not installed -- we do
    not silently fall back, since a caller explicitly requesting fpocket wants
    its (learned/geometric) pocket detection, not our simple cutoff heuristic.
    """
    if shutil.which("fpocket") is None:
        raise FileNotFoundError(
            "fpocket is not installed or not on PATH. Install it from "
            "https://github.com/Discngine/fpocket, or use `detect_pocket_residues` "
            "with a co-crystallized/reference ligand instead."
        )
    pdb_path = Path(pdb_path)
    workdir = Path(tempfile.mkdtemp(prefix="fpocket_"))
    local_pdb = workdir / pdb_path.name
    shutil.copy(pdb_path, local_pdb)
    subprocess.run(["fpocket", "-f", str(local_pdb)], check=True, cwd=workdir)
    out_dir = workdir / f"{local_pdb.stem}_out"
    if not out_dir.exists():
        raise RuntimeError(f"fpocket did not produce expected output directory: {out_dir}")
    return out_dir
