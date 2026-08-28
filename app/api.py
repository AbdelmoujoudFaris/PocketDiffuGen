"""FastAPI REST API for programmatic access to generation and analysis.

    uvicorn app.api:app --reload

Endpoints are intentionally synchronous/blocking for simplicity; put a real
task queue (Celery/RQ) in front for production multi-user deployment, since
generation and analysis can take from seconds to minutes per request.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from pocketdiffugen.analysis.admet import RDKitADMETPredictor
from pocketdiffugen.analysis.moses_metrics import compute_moses_metrics
from pocketdiffugen.data.featurization import ATOM_TYPES, RESIDUE_TYPES, featurize_pocket, pad_batch
from pocketdiffugen.generation.batch_generate import decode_to_mols
from pocketdiffugen.generation.sampler import DiffusionSampler
from pocketdiffugen.models.equivariant_diffusion import DiffusionSchedule, EquivariantDiffusionModel
from pocketdiffugen.models.pocket_encoder import PocketEncoder
from pocketdiffugen.synthesis.planner import SynthesisPlanner
from pocketdiffugen.synthesis.retrosynthesis import HeuristicRetrosynthesisEngine
from pocketdiffugen.synthesis.sa_score import SAScorer
from pocketdiffugen.utils.chem import load_pocket_from_pdb

app = FastAPI(
    title="PocketDiffuGEN API",
    description="Structure-based de novo molecule generation with a closed-loop synthesis and preclinical analysis pipeline.",
    version="0.1.0",
)


class GenerateRequest(BaseModel):
    pdb_text: str
    checkpoint_path: str
    ligand_resname: str | None = None
    num_molecules: int = 20
    num_ligand_atoms: int = 30
    guidance_scale: float = 1.0
    num_diffusion_steps: int = 200
    apply_synthesis_filter: bool = True
    sa_threshold: float = 4.5
    max_retro_steps: int = 5


class GenerateResponse(BaseModel):
    n_generated: int
    n_valid: int
    n_accepted: int
    smiles: list[str]
    moses_metrics: dict


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest) -> GenerateResponse:
    if not Path(req.checkpoint_path).exists():
        raise HTTPException(status_code=400, detail=f"Checkpoint not found: {req.checkpoint_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    with tempfile.NamedTemporaryFile("w", suffix=".pdb", delete=False) as f:
        f.write(req.pdb_text)
        pdb_path = f.name

    try:
        residues = load_pocket_from_pdb(pdb_path, ligand_resname=req.ligand_resname)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    pocket_feats = featurize_pocket(residues)
    p_atom_type, p_mask = pad_batch([pocket_feats["atom_type"]])
    p_residue_type, _ = pad_batch([pocket_feats["residue_type"]])
    p_coords, _ = pad_batch([pocket_feats["coords"]])
    p_atom_type = torch.from_numpy(p_atom_type).to(device)
    p_residue_type = torch.from_numpy(p_residue_type).to(device)
    p_coords = torch.from_numpy(p_coords).to(device)
    p_mask = torch.from_numpy(p_mask).to(device)

    num_atom_types = len(ATOM_TYPES)
    ckpt = torch.load(req.checkpoint_path, map_location=device)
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
    pocket_h = pocket_h.expand(req.num_molecules, -1, -1)
    pocket_x = pocket_x.expand(req.num_molecules, -1, -1)
    pocket_mask = p_mask.expand(req.num_molecules, -1, -1)

    sampler = DiffusionSampler(model, DiffusionSchedule(), num_steps=req.num_diffusion_steps, guidance_scale=req.guidance_scale)
    with torch.no_grad():
        traj = sampler.sample(req.num_ligand_atoms, pocket_h, pocket_x, pocket_mask, num_atom_types)
    ligand_mask = torch.ones(req.num_molecules, req.num_ligand_atoms, 1, device=device)
    mols = decode_to_mols(traj.final_h, traj.final_x, ligand_mask)
    n_valid = sum(1 for m in mols if m is not None)

    if req.apply_synthesis_filter:
        planner = SynthesisPlanner(
            retro_engine=HeuristicRetrosynthesisEngine(), sa_scorer=SAScorer(),
            sa_threshold=req.sa_threshold, max_steps=req.max_retro_steps,
        )
        accepted, _ = planner.filter_candidates(mols)
        smiles = [v.smiles for v in accepted]
    else:
        from rdkit import Chem

        smiles = [Chem.MolToSmiles(m) for m in mols if m is not None]

    moses = compute_moses_metrics(mols)
    return GenerateResponse(
        n_generated=req.num_molecules, n_valid=n_valid, n_accepted=len(smiles),
        smiles=smiles, moses_metrics=moses,
    )


class ADMETRequest(BaseModel):
    smiles: list[str]


@app.post("/admet")
def admet(req: ADMETRequest) -> dict:
    from rdkit import Chem

    mols = [Chem.MolFromSmiles(s) for s in req.smiles]
    scores = RDKitADMETPredictor().predict(mols)
    return {k: v.tolist() for k, v in scores.items()}
