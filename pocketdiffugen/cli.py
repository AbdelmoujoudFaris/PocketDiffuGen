"""PocketDiffuGEN command-line interface.

    pocketdiffugen generate --pdb 4EK4.pdb --ligand-resname STU --checkpoint ckpt.pt --num-molecules 100
    pocketdiffugen analyze --sdf generated.sdf --pdb 4EK4.pdb --out-dir analysis_runs/4EK4
    pocketdiffugen report --sdf generated.sdf --scores scores.csv --out report.html
"""
from __future__ import annotations

from pathlib import Path

import typer

from pocketdiffugen.utils.logging import setup_logging

app = typer.Typer(help="PocketDiffuGEN: pocket-conditioned equivariant diffusion for de novo drug design.")


@app.command()
def generate(
    pdb: str = typer.Option(..., help="Path to the target protein structure (PDB format)."),
    checkpoint: str = typer.Option(..., help="Path to a trained diffusion model checkpoint (.pt)."),
    ligand_resname: str | None = typer.Option(None, help="Co-crystallized ligand HETATM resname, for pocket detection."),
    num_molecules: int = typer.Option(100, help="Number of candidate molecules to generate."),
    num_ligand_atoms: int = typer.Option(30, help="Number of heavy atoms per generated ligand."),
    guidance_scale: float = typer.Option(1.0, help="Classifier-free guidance strength."),
    num_diffusion_steps: int = typer.Option(200, help="Number of reverse-diffusion steps."),
    out_sdf: str = typer.Option("generated.sdf", help="Output SDF path for decoded molecules."),
    device: str = typer.Option("cuda", help="'cuda' or 'cpu'."),
) -> None:
    """Generate candidate molecules for a target pocket from a trained checkpoint."""
    setup_logging()
    import torch

    from pocketdiffugen.data.featurization import featurize_pocket, pad_batch
    from pocketdiffugen.generation.batch_generate import decode_to_mols
    from pocketdiffugen.generation.sampler import DiffusionSampler
    from pocketdiffugen.models.equivariant_diffusion import (
        DiffusionSchedule,
        EquivariantDiffusionModel,
    )
    from pocketdiffugen.models.pocket_encoder import PocketEncoder
    from pocketdiffugen.utils.chem import load_pocket_from_pdb, mols_to_sdf

    if not Path(checkpoint).exists():
        raise typer.BadParameter(
            f"Checkpoint not found: {checkpoint}. Train one with `pocketdiffugen train` "
            "or see docs/getting_started.md for pre-training instructions -- no "
            "checkpoints ship with this repo (see README's 'Checkpoints' section)."
        )

    device = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    ckpt = torch.load(checkpoint, map_location=device)

    residues = load_pocket_from_pdb(pdb, ligand_resname=ligand_resname)
    pocket_feats = featurize_pocket(residues)
    (p_atom_type, p_mask) = pad_batch([pocket_feats["atom_type"]])
    (p_residue_type, _) = pad_batch([pocket_feats["residue_type"]])
    (p_coords, _) = pad_batch([pocket_feats["coords"]])

    p_atom_type = torch.from_numpy(p_atom_type).to(device)
    p_residue_type = torch.from_numpy(p_residue_type).to(device)
    p_coords = torch.from_numpy(p_coords).to(device)
    p_mask = torch.from_numpy(p_mask).to(device)

    num_atom_types = p_atom_type.shape[-1]
    from pocketdiffugen.data.featurization import RESIDUE_TYPES

    pocket_encoder = PocketEncoder(num_atom_types=num_atom_types, num_residue_types=len(RESIDUE_TYPES)).to(device)
    model = EquivariantDiffusionModel(num_atom_types=num_atom_types, pocket_context_dim=pocket_encoder.egnn.embed_out.out_features).to(device)
    pocket_encoder.load_state_dict(ckpt["pocket_encoder"])
    model.load_state_dict(ckpt["model"])
    model.eval()
    pocket_encoder.eval()

    with torch.no_grad():
        pocket_h, pocket_x = pocket_encoder(p_atom_type, p_residue_type, p_coords, p_mask)

    sampler = DiffusionSampler(model, DiffusionSchedule(), num_steps=num_diffusion_steps, guidance_scale=guidance_scale)
    pocket_h = pocket_h.expand(num_molecules, -1, -1)
    pocket_x = pocket_x.expand(num_molecules, -1, -1)
    pocket_mask = p_mask.expand(num_molecules, -1, -1)

    with torch.no_grad():
        traj = sampler.sample(num_ligand_atoms, pocket_h, pocket_x, pocket_mask, num_atom_types)
    ligand_mask = torch.ones(num_molecules, num_ligand_atoms, 1, device=device)
    mols = decode_to_mols(traj.final_h, traj.final_x, ligand_mask)

    n_valid = sum(1 for m in mols if m is not None)
    typer.echo(f"Decoded {n_valid}/{num_molecules} valid molecules -> {out_sdf}")
    mols_to_sdf(mols, out_sdf)


@app.command()
def analyze(
    sdf: str = typer.Option(..., help="SDF of generated molecules to analyze."),
    pdb: str | None = typer.Option(None, help="Target PDB, for docking/off-target/MD context."),
    out_dir: str = typer.Option("analysis_runs/run", help="Directory for analysis outputs."),
) -> None:
    """Run the RDKit-native analysis suite (MOSES metrics, ADMET descriptors,
    scaffold novelty, SA scoring) that needs no external binaries. Docking/MD
    require the respective tools installed -- see `docs/getting_started.md`
    and `pocketdiffugen.analysis.docking` / `.md` for those steps."""
    setup_logging()
    import pandas as pd

    from pocketdiffugen.analysis.admet import RDKitADMETPredictor
    from pocketdiffugen.analysis.moses_metrics import compute_moses_metrics
    from pocketdiffugen.analysis.novelty import murcko_scaffold
    from pocketdiffugen.synthesis.sa_score import SAScorer
    from pocketdiffugen.utils.chem import mols_from_sdf

    mols = mols_from_sdf(sdf)
    moses = compute_moses_metrics(mols)
    admet = RDKitADMETPredictor().predict(mols)
    sa = SAScorer().batch_score(mols)
    scaffolds = [murcko_scaffold(m) for m in mols]

    out_dir_path = Path(out_dir)
    out_dir_path.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame({"smiles": [__import__("rdkit").Chem.MolToSmiles(m) if m else None for m in mols], "sa_score": sa, "scaffold": scaffolds})
    for k, v in admet.items():
        df[f"admet_{k}"] = v
    df.to_csv(out_dir_path / "properties.csv", index=False)

    typer.echo(f"MOSES metrics: {moses}")
    typer.echo(f"Wrote per-molecule properties -> {out_dir_path / 'properties.csv'}")


@app.command()
def report(
    sdf: str = typer.Option(..., help="SDF of generated molecules."),
    properties_csv: str = typer.Option(..., help="CSV from `pocketdiffugen analyze` (or your own) with a score column."),
    out: str = typer.Option("report.html", help="Output HTML report path."),
    score_column: str = typer.Option("sa_score", help="Column in properties_csv to rank candidates by (lower assumed better for sa_score; pass your own reward column for RL-ranked output)."),
    run_name: str | None = typer.Option(None),
) -> None:
    """Generate the self-contained HTML report for a completed run."""
    setup_logging()
    import pandas as pd

    from pocketdiffugen.analysis.report import generate_report
    from pocketdiffugen.utils.chem import mols_from_sdf

    mols = mols_from_sdf(sdf)
    df = pd.read_csv(properties_csv)
    path = generate_report(mols, df, out, run_name=run_name, score_column=score_column)
    typer.echo(f"Report written to {path}")


if __name__ == "__main__":
    app()
