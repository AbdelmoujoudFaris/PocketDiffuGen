"""Docking wrappers: AutoDock Vina and GNINA, both driven via subprocess calls
to the real binaries. Neither is bundled with this package (they are
independently licensed, compiled tools) -- these classes shell out to
`vina` / `gnina` on PATH and raise `FileNotFoundError` with install
instructions if missing, rather than returning a placeholder score.

Both wrappers expect the receptor and ligand already prepared as PDBQT (see
`prepare_receptor`/`prepare_ligand`, which wrap Open Babel's `obabel` CLI).
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass
class DockingResult:
    ligand_path: str
    score: float
    pose_pdbqt_path: str
    raw_output: str


def _require_binary(name: str, install_hint: str) -> None:
    if shutil.which(name) is None:
        raise FileNotFoundError(f"'{name}' not found on PATH. {install_hint}")


def prepare_ligand_pdbqt(sdf_or_mol_path: str, out_pdbqt: str) -> str:
    _require_binary("obabel", "Install Open Babel: https://openbabel.org/wiki/Category:Installation")
    subprocess.run(["obabel", sdf_or_mol_path, "-O", out_pdbqt, "--gen3d"], check=True, capture_output=True)
    return out_pdbqt


def prepare_receptor_pdbqt(pdb_path: str, out_pdbqt: str) -> str:
    _require_binary("obabel", "Install Open Babel: https://openbabel.org/wiki/Category:Installation")
    subprocess.run(["obabel", pdb_path, "-O", out_pdbqt, "-xr"], check=True, capture_output=True)
    return out_pdbqt


class VinaDocking:
    def __init__(self, exhaustiveness: int = 8, num_modes: int = 9) -> None:
        self.exhaustiveness = exhaustiveness
        self.num_modes = num_modes

    def dock(
        self,
        receptor_pdbqt: str,
        ligand_pdbqt: str,
        center: tuple[float, float, float],
        box_size: tuple[float, float, float] = (20.0, 20.0, 20.0),
        out_dir: str | None = None,
    ) -> DockingResult:
        _require_binary(
            "vina",
            "Install AutoDock Vina: https://vina.scripps.edu/ (or `conda install -c conda-forge vina`).",
        )
        out_dir = out_dir or tempfile.mkdtemp(prefix="vina_")
        out_path = str(Path(out_dir) / (Path(ligand_pdbqt).stem + "_docked.pdbqt"))

        cmd = [
            "vina",
            "--receptor", receptor_pdbqt,
            "--ligand", ligand_pdbqt,
            "--center_x", str(center[0]), "--center_y", str(center[1]), "--center_z", str(center[2]),
            "--size_x", str(box_size[0]), "--size_y", str(box_size[1]), "--size_z", str(box_size[2]),
            "--exhaustiveness", str(self.exhaustiveness),
            "--num_modes", str(self.num_modes),
            "--out", out_path,
        ]
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        score = self._parse_best_affinity(result.stdout)
        return DockingResult(ligand_path=ligand_pdbqt, score=score, pose_pdbqt_path=out_path, raw_output=result.stdout)

    @staticmethod
    def _parse_best_affinity(vina_stdout: str) -> float:
        # Vina's table rows look like: "   1       -8.3      0.000      0.000"
        for line in vina_stdout.splitlines():
            m = re.match(r"\s*1\s+(-?\d+\.\d+)", line)
            if m:
                return float(m.group(1))
        raise RuntimeError(f"Could not parse a binding affinity from Vina output:\n{vina_stdout}")


class GninaDocking:
    """CNN-rescored docking via GNINA (a Vina fork with a trained CNN scoring
    function). Accepts receptor/ligand in PDB/SDF/PDBQT -- GNINA itself
    handles more formats natively than Vina."""

    def __init__(self, exhaustiveness: int = 8, cnn_scoring: str = "rescore") -> None:
        self.exhaustiveness = exhaustiveness
        self.cnn_scoring = cnn_scoring

    def dock(
        self,
        receptor_path: str,
        ligand_path: str,
        center: tuple[float, float, float],
        box_size: tuple[float, float, float] = (20.0, 20.0, 20.0),
        out_dir: str | None = None,
    ) -> DockingResult:
        _require_binary("gnina", "Install GNINA: https://github.com/gnina/gnina#installation")
        out_dir = out_dir or tempfile.mkdtemp(prefix="gnina_")
        out_path = str(Path(out_dir) / (Path(ligand_path).stem + "_gnina_docked.sdf"))

        cmd = [
            "gnina",
            "--receptor", receptor_path,
            "--ligand", ligand_path,
            "--center_x", str(center[0]), "--center_y", str(center[1]), "--center_z", str(center[2]),
            "--size_x", str(box_size[0]), "--size_y", str(box_size[1]), "--size_z", str(box_size[2]),
            "--exhaustiveness", str(self.exhaustiveness),
            "--cnn_scoring", self.cnn_scoring,
            "--out", out_path,
        ]
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        score = self._parse_best_cnn_affinity(result.stdout)
        return DockingResult(ligand_path=ligand_path, score=score, pose_pdbqt_path=out_path, raw_output=result.stdout)

    @staticmethod
    def _parse_best_cnn_affinity(gnina_stdout: str) -> float:
        for line in gnina_stdout.splitlines():
            m = re.match(r"\s*1\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)", line)
            if m:
                return float(m.group(2))  # CNNaffinity column
        raise RuntimeError(f"Could not parse a CNN affinity from GNINA output:\n{gnina_stdout}")
