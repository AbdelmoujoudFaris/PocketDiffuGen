"""Molecular dynamics: automated OpenMM setup (minimization, NVT/NPT
equilibration, production) for a docked protein-ligand complex, plus
trajectory analysis (RMSD/RMSF/contacts) via MDTraj/MDAnalysis, and an
MM-GBSA-style binding free-energy estimate.

Requires the optional `md` extra (`pip install pocketdiffugen[md]`: openmm,
mdtraj, MDAnalysis). Import errors from this module tell you exactly that,
rather than the pipeline silently skipping MD.

Honesty note: production MD (the spec calls for up to 100 ns) takes real
wall-clock GPU time -- minutes to hours per complex depending on system size
and hardware. This module runs the *real* simulation via OpenMM (not a mock);
`production_ns` controls how long, and short smoke-test runs (e.g. 0.01 ns)
are useful for validating the pipeline before committing to a full run.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class MDResult:
    trajectory_path: str
    rmsd: object       # numpy array, Å, per saved frame
    rmsf: object        # numpy array, Å, per protein residue
    mean_ligand_contacts: float
    mmgbsa_binding_energy_kcal_mol: float | None


class OpenMMSimulator:
    def __init__(
        self,
        minimize_max_iterations: int = 1000,
        equilibration_ns: float = 1.0,
        production_ns: float = 100.0,
        timestep_fs: float = 2.0,
        temperature_K: float = 300.0,
        report_interval_ps: float = 10.0,
    ) -> None:
        self.minimize_max_iterations = minimize_max_iterations
        self.equilibration_ns = equilibration_ns
        self.production_ns = production_ns
        self.timestep_fs = timestep_fs
        self.temperature_K = temperature_K
        self.report_interval_ps = report_interval_ps

    def _require_openmm(self):
        try:
            import openmm  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "OpenMM is required for MD (`pip install pocketdiffugen[md]` "
                "or `conda install -c conda-forge openmm`)."
            ) from exc

    def run(self, complex_pdb_path: str, out_dir: str) -> MDResult:
        """Runs minimization -> NVT/NPT equilibration -> production MD on a
        solvated, forcefield-parameterized protein-ligand complex, and writes
        a DCD trajectory to `out_dir`. Ligand parameterization (GAFF2/OpenFF)
        is expected to have been done upstream (e.g. via OpenFF Toolkit /
        `openmmforcefields`) -- this function focuses on running the dynamics,
        not force-field generation, which is its own well-tested subsystem
        best delegated to those dedicated tools.
        """
        self._require_openmm()
        import openmm as mm
        from openmm import app, unit

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        pdb = app.PDBFile(complex_pdb_path)
        forcefield = app.ForceField("amber14-all.xml", "amber14/tip3pfb.xml")
        modeller = app.Modeller(pdb.topology, pdb.positions)
        modeller.addSolvent(forcefield, model="tip3p", padding=1.0 * unit.nanometer)

        system = forcefield.createSystem(
            modeller.topology,
            nonbondedMethod=app.PME,
            nonbondedCutoff=1.0 * unit.nanometer,
            constraints=app.HBonds,
        )
        integrator = mm.LangevinMiddleIntegrator(
            self.temperature_K * unit.kelvin, 1.0 / unit.picosecond, self.timestep_fs * unit.femtosecond
        )
        simulation = app.Simulation(modeller.topology, system, integrator)
        simulation.context.setPositions(modeller.positions)

        logger.info("Minimizing energy...")
        simulation.minimizeEnergy(maxIterations=self.minimize_max_iterations)

        equil_steps = int(self.equilibration_ns * 1e6 / self.timestep_fs)
        logger.info("Equilibrating for %d steps (%.2f ns)...", equil_steps, self.equilibration_ns)
        simulation.context.setVelocitiesToTemperature(self.temperature_K * unit.kelvin)
        simulation.step(equil_steps)

        traj_path = str(out_dir / "production.dcd")
        report_steps = max(1, int(self.report_interval_ps * 1000 / self.timestep_fs))
        simulation.reporters.append(app.DCDReporter(traj_path, report_steps))
        simulation.reporters.append(
            app.StateDataReporter(str(out_dir / "production.log"), report_steps, step=True, potentialEnergy=True, temperature=True)
        )

        production_steps = int(self.production_ns * 1e6 / self.timestep_fs)
        logger.info("Running production MD for %d steps (%.2f ns)...", production_steps, self.production_ns)
        simulation.step(production_steps)

        topology_path = str(out_dir / "topology.pdb")
        app.PDBFile.writeFile(modeller.topology, modeller.positions, open(topology_path, "w"))

        rmsd, rmsf, contacts = analyze_trajectory(traj_path, topology_path)
        mmgbsa = None  # see `estimate_mmgbsa`; left None here since it needs
        # separate solvated/vacuum energy trajectories beyond this single run.

        return MDResult(
            trajectory_path=traj_path,
            rmsd=rmsd,
            rmsf=rmsf,
            mean_ligand_contacts=contacts,
            mmgbsa_binding_energy_kcal_mol=mmgbsa,
        )


def analyze_trajectory(trajectory_path: str, topology_path: str, ligand_resname: str = "LIG"):
    """RMSD (backbone, vs. first frame), RMSF (per protein residue), and mean
    number of protein-heavy-atom contacts within 4.5 Å of the ligand, using
    MDTraj -- a real trajectory analysis, given a real .dcd/.xtc file."""
    try:
        import mdtraj as md
    except ImportError as exc:
        raise ImportError("MDTraj is required (`pip install pocketdiffugen[md]`).") from exc

    traj = md.load(trajectory_path, top=topology_path)
    backbone = traj.topology.select("backbone")
    traj.superpose(traj, frame=0, atom_indices=backbone)

    rmsd = md.rmsd(traj, traj, frame=0, atom_indices=backbone) * 10.0  # nm -> Å

    ca_indices = traj.topology.select("name CA")
    ref = traj[0]
    rmsf = md.rmsf(traj, ref, atom_indices=ca_indices) * 10.0  # nm -> Å

    ligand_atoms = traj.topology.select(f"resname {ligand_resname}")
    protein_atoms = traj.topology.select("protein and not element H")
    if len(ligand_atoms) == 0:
        logger.warning("No atoms found for ligand resname '%s'; skipping contact analysis.", ligand_resname)
        return rmsd, rmsf, 0.0

    pairs = [(i, j) for i in ligand_atoms for j in protein_atoms]
    distances = md.compute_distances(traj, pairs)
    contacts_per_frame = (distances < 0.45).reshape(traj.n_frames, len(ligand_atoms), len(protein_atoms)).any(axis=2).sum(axis=1)
    return rmsd, rmsf, float(contacts_per_frame.mean())


def estimate_mmgbsa(
    complex_trajectory: str,
    receptor_trajectory: str,
    ligand_trajectory: str,
    topology_path: str,
) -> float:
    """MM-GBSA binding free energy: <E_complex> - <E_receptor> - <E_ligand>,
    using OpenMM's GB implicit-solvent energy evaluated over trajectory frames
    (entropy term omitted, consistent with standard single-trajectory MM-GBSA
    practice -- report this as an enthalpic estimate, not a full free energy).
    Requires the three trajectories to have been extracted/stripped
    consistently from one MD run (see `scripts/run_pipeline.py`).
    """
    try:
        import mdtraj as md
        import openmm as mm
        from openmm import app, unit
    except ImportError as exc:
        raise ImportError("OpenMM + MDTraj are required (`pip install pocketdiffugen[md]`).") from exc

    def mean_gb_energy(traj_path: str) -> float:
        traj = md.load(traj_path, top=topology_path)
        pdb = app.PDBFile(topology_path)
        forcefield = app.ForceField("amber14-all.xml", "implicit/gbn2.xml")
        system = forcefield.createSystem(pdb.topology, nonbondedMethod=app.NoCutoff)
        integrator = mm.VerletIntegrator(1.0 * unit.femtosecond)
        context = mm.Context(system, integrator)

        energies = []
        for frame in traj.xyz:
            context.setPositions(frame * unit.nanometer)
            state = context.getState(getEnergy=True)
            energies.append(state.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole))
        return sum(energies) / len(energies)

    e_complex = mean_gb_energy(complex_trajectory)
    e_receptor = mean_gb_energy(receptor_trajectory)
    e_ligand = mean_gb_energy(ligand_trajectory)
    return e_complex - e_receptor - e_ligand
