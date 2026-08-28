"""End-to-end pipeline: PDB code -> generated molecules -> synthesis-feasibility
filter -> RDKit-native analysis -> single HTML report.

    python scripts/run_pipeline.py --pdb data/targets/AKT1.pdb --checkpoint checkpoints/diffusion/akt1.pt \\
        --num-molecules 200 --out-dir analysis_runs/akt1_run1

This wires together pieces that also work standalone via the `pocketdiffugen`
CLI; it exists so "one command, one target, one report" works exactly as
described in the README's end-to-end example. Docking/MD are intentionally
excluded from this default run (they need external binaries + real compute
time) -- see `docs/getting_started.md` for adding those stages.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
import torch

from pocketdiffugen.analysis.admet import RDKitADMETPredictor
from pocketdiffugen.analysis.moses_metrics import compute_moses_metrics
from pocketdiffugen.analysis.novelty import murcko_scaffold
from pocketdiffugen.analysis.report import generate_report
from pocketdiffugen.data.featurization import ATOM_TYPES, RESIDUE_TYPES, featurize_pocket, pad_batch
from pocketdiffugen.generation.batch_generate import decode_to_mols
from pocketdiffugen.generation.sampler import DiffusionSampler
from pocketdiffugen.models.equivariant_diffusion import DiffusionSchedule, EquivariantDiffusionModel
from pocketdiffugen.models.pocket_encoder import PocketEncoder
from pocketdiffugen.synthesis.planner import SynthesisPlanner
from pocketdiffugen.synthesis.retrosynthesis import HeuristicRetrosynthesisEngine
from pocketdiffugen.synthesis.sa_score import SAScorer
from pocketdiffugen.utils.chem import load_pocket_from_pdb, mols_to_sdf
from pocketdiffugen.utils.logging import setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdb", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--ligand-resname", default=None)
    parser.add_argument("--num-molecules", type=int, default=200)
    parser.add_argument("--num-ligand-atoms", type=int, default=30)
    parser.add_argument("--sa-threshold", type=float, default=4.5)
    parser.add_argument("--max-retro-steps", type=int, default=5)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    setup_logging()
    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Step 1/5: loading pocket from %s", args.pdb)
    residues = load_pocket_from_pdb(args.pdb, ligand_resname=args.ligand_resname)
    pocket_feats = featurize_pocket(residues)
    p_atom_type, p_mask = pad_batch([pocket_feats["atom_type"]])
    p_residue_type, _ = pad_batch([pocket_feats["residue_type"]])
    p_coords, _ = pad_batch([pocket_feats["coords"]])
    p_atom_type = torch.from_numpy(p_atom_type).to(device)
    p_residue_type = torch.from_numpy(p_residue_type).to(device)
    p_coords = torch.from_numpy(p_coords).to(device)
    p_mask = torch.from_numpy(p_mask).to(device)

    logger.info("Step 2/5: loading checkpoint & generating %d candidates", args.num_molecules)
    ckpt = torch.load(args.checkpoint, map_location=device)
    num_atom_types = len(ATOM_TYPES)
    pocket_encoder = PocketEncoder(num_atom_types=num_atom_types, num_residue_types=len(RESIDUE_TYPES)).to(device)
    model = EquivariantDiffusionModel(
        num_atom_types=num_atom_types, pocket_context_dim=pocket_encoder.egnn.embed_out.out_features
    ).to(device)
    pocket_encoder.load_state_dict(ckpt["pocket_encoder"])
    model.load_state_dict(ckpt["model"])
    model.eval()
    pocket_encoder.eval()

    with torch.no_grad():
        pocket_h, pocket_x = pocket_encoder(p_atom_type, p_residue_type, p_coords, p_mask)
    pocket_h = pocket_h.expand(args.num_molecules, -1, -1)
    pocket_x = pocket_x.expand(args.num_molecules, -1, -1)
    pocket_mask = p_mask.expand(args.num_molecules, -1, -1)

    sampler = DiffusionSampler(model, DiffusionSchedule())
    with torch.no_grad():
        traj = sampler.sample(args.num_ligand_atoms, pocket_h, pocket_x, pocket_mask, num_atom_types)
    ligand_mask = torch.ones(args.num_molecules, args.num_ligand_atoms, 1, device=device)
    mols = decode_to_mols(traj.final_h, traj.final_x, ligand_mask)
    n_valid = sum(1 for m in mols if m is not None)
    logger.info("Decoded %d/%d valid molecules", n_valid, args.num_molecules)
    mols_to_sdf(mols, str(out_dir / "generated_raw.sdf"))

    logger.info("Step 3/5: synthesis-feasibility filtering (SAscore < %.1f, <=%d retro steps)", args.sa_threshold, args.max_retro_steps)
    planner = SynthesisPlanner(
        retro_engine=HeuristicRetrosynthesisEngine(),
        sa_scorer=SAScorer(),
        sa_threshold=args.sa_threshold,
        max_steps=args.max_retro_steps,
    )
    accepted, rejected = planner.filter_candidates(mols)
    logger.info("Synthesis planner: %d accepted, %d rejected", len(accepted), len(rejected))

    accepted_mols = [__import__("rdkit").Chem.MolFromSmiles(v.smiles) for v in accepted]

    logger.info("Step 4/5: running RDKit-native analysis on accepted candidates")
    admet = RDKitADMETPredictor().predict(accepted_mols)
    scaffolds = [murcko_scaffold(m) for m in accepted_mols]
    moses = compute_moses_metrics(accepted_mols)

    df = pd.DataFrame(
        {
            "smiles": [v.smiles for v in accepted],
            "sa_score": [v.sa_score for v in accepted],
            "retro_steps": [v.route.num_steps for v in accepted],
            "retro_cost_usd": [v.route.estimated_cost_usd for v in accepted],
            "scaffold": scaffolds,
        }
    )
    for k, v in admet.items():
        df[f"admet_{k}"] = v
    df["total_reward"] = (
        df.get("admet_qed", 0) + (1 - (df["sa_score"] - 1) / 9).clip(0, 1) - 0.05 * df["retro_steps"]
    )
    df.to_csv(out_dir / "candidates.csv", index=False)

    logger.info("Step 5/5: writing HTML report")
    report_path = generate_report(
        accepted_mols, df, out_dir / "report.html",
        run_name=Path(args.pdb).stem, score_column="total_reward",
        justification_column=None,
    )
    logger.info("MOSES metrics on accepted set: %s", moses)
    logger.info("Pipeline complete. Report: %s", report_path)


if __name__ == "__main__":
    main()
