import importlib.util

import pytest

from pocketdiffugen.analysis.md import OpenMMSimulator, analyze_trajectory, estimate_mmgbsa

_OPENMM_INSTALLED = importlib.util.find_spec("openmm") is not None


@pytest.mark.skipif(_OPENMM_INSTALLED, reason="OpenMM is installed on this machine")
def test_openmm_simulator_raises_without_openmm(tmp_path):
    sim = OpenMMSimulator(production_ns=0.001, equilibration_ns=0.001)
    with pytest.raises(ImportError, match="OpenMM"):
        sim.run(str(tmp_path / "complex.pdb"), str(tmp_path / "out"))


@pytest.mark.skipif(not _OPENMM_INSTALLED, reason="requires OpenMM to reach the file-loading step")
def test_openmm_simulator_reaches_pdb_loading_with_missing_file(tmp_path):
    # With OpenMM present, `_require_openmm` passes and the real failure mode
    # for a nonexistent complex is a file-not-found from OpenMM's PDB loader --
    # confirms the guard clause doesn't swallow real downstream errors.
    sim = OpenMMSimulator(production_ns=0.001, equilibration_ns=0.001)
    with pytest.raises(FileNotFoundError):
        sim.run(str(tmp_path / "complex.pdb"), str(tmp_path / "out"))


def test_analyze_trajectory_raises_without_mdtraj(tmp_path):
    with pytest.raises(ImportError, match="MDTraj"):
        analyze_trajectory(str(tmp_path / "traj.dcd"), str(tmp_path / "top.pdb"))


def test_estimate_mmgbsa_raises_without_dependencies(tmp_path):
    with pytest.raises(ImportError):
        estimate_mmgbsa(
            str(tmp_path / "c.dcd"), str(tmp_path / "r.dcd"), str(tmp_path / "l.dcd"), str(tmp_path / "top.pdb")
        )
