"""Interactive Streamlit app for pocket-conditioned generation + analysis.

    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
import torch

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

st.set_page_config(page_title="PocketDiffuGEN", layout="wide")
st.title("PocketDiffuGEN")
st.caption("3D pocket-conditioned equivariant diffusion for target-specific de novo drug design.")

with st.sidebar:
    st.header("Target & checkpoint")
    pdb_file = st.file_uploader("Target protein (PDB)", type=["pdb"])
    ligand_resname = st.text_input("Co-crystallized ligand resname (for pocket detection)", value="")
    checkpoint_path = st.text_input("Diffusion checkpoint path (.pt)", value="checkpoints/diffusion/epoch_final.pt")

    st.header("Generation settings")
    num_molecules = st.slider("Number of molecules", 1, 500, 50)
    num_ligand_atoms = st.slider("Ligand heavy-atom count", 5, 60, 30)
    guidance_scale = st.slider("Guidance scale", 0.0, 5.0, 1.0)
    num_steps = st.slider("Diffusion steps", 20, 1000, 200)

    st.header("Synthesis filter")
    apply_filter = st.checkbox("Apply SynthesisPlanner filter", value=True)
    sa_threshold = st.slider("SAscore threshold", 1.0, 10.0, 4.5)
    max_retro_steps = st.slider("Max retrosynthesis steps", 1, 10, 5)

    run_button = st.button("Generate", type="primary")

if run_button:
    if pdb_file is None:
        st.error("Upload a target PDB file first.")
        st.stop()
    if not Path(checkpoint_path).exists():
        st.error(
            f"Checkpoint not found: {checkpoint_path}. Train one with "
            "`python scripts/train_diffusion.py` or provide a path to an existing one -- "
            "no checkpoints ship with this repo."
        )
        st.stop()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    with tempfile.NamedTemporaryFile("wb", suffix=".pdb", delete=False) as f:
        f.write(pdb_file.getvalue())
        pdb_path = f.name

    with st.spinner("Detecting binding pocket..."):
        try:
            residues = load_pocket_from_pdb(pdb_path, ligand_resname=ligand_resname or None)
        except ValueError as exc:
            st.error(str(exc))
            st.stop()
        pocket_feats = featurize_pocket(residues)
        p_atom_type, p_mask = pad_batch([pocket_feats["atom_type"]])
        p_residue_type, _ = pad_batch([pocket_feats["residue_type"]])
        p_coords, _ = pad_batch([pocket_feats["coords"]])
        p_atom_type = torch.from_numpy(p_atom_type).to(device)
        p_residue_type = torch.from_numpy(p_residue_type).to(device)
        p_coords = torch.from_numpy(p_coords).to(device)
        p_mask = torch.from_numpy(p_mask).to(device)
    st.success(f"Pocket detected: {len(residues)} residues.")

    with st.spinner("Loading model & sampling..."):
        num_atom_types = len(ATOM_TYPES)
        ckpt = torch.load(checkpoint_path, map_location=device)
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
        pocket_h = pocket_h.expand(num_molecules, -1, -1)
        pocket_x = pocket_x.expand(num_molecules, -1, -1)
        pocket_mask = p_mask.expand(num_molecules, -1, -1)

        sampler = DiffusionSampler(model, DiffusionSchedule(), num_steps=num_steps, guidance_scale=guidance_scale)
        with torch.no_grad():
            traj = sampler.sample(num_ligand_atoms, pocket_h, pocket_x, pocket_mask, num_atom_types)
        ligand_mask = torch.ones(num_molecules, num_ligand_atoms, 1, device=device)
        mols = decode_to_mols(traj.final_h, traj.final_x, ligand_mask)

    n_valid = sum(1 for m in mols if m is not None)
    st.info(f"Decoded {n_valid}/{num_molecules} chemically valid molecules.")

    final_mols = mols
    if apply_filter:
        with st.spinner("Running SynthesisPlanner (SA score + retrosynthesis)..."):
            planner = SynthesisPlanner(
                retro_engine=HeuristicRetrosynthesisEngine(), sa_scorer=SAScorer(),
                sa_threshold=sa_threshold, max_steps=max_retro_steps,
            )
            accepted, rejected = planner.filter_candidates(mols)
        st.info(f"SynthesisPlanner: {len(accepted)} accepted, {len(rejected)} rejected.")
        from rdkit import Chem

        final_mols = [Chem.MolFromSmiles(v.smiles) for v in accepted]
        sa_scores = [v.sa_score for v in accepted]
        retro_steps = [v.route.num_steps for v in accepted]
    else:
        sa_scores = SAScorer().batch_score(final_mols).tolist()
        retro_steps = [None] * len(final_mols)

    moses = compute_moses_metrics(final_mols)
    cols = st.columns(4)
    cols[0].metric("Validity", f"{moses['validity']:.1%}")
    cols[1].metric("Uniqueness", f"{moses['uniqueness']:.1%}")
    cols[2].metric("Internal diversity", f"{moses['internal_diversity']:.3f}")
    cols[3].metric("Accepted candidates", len(final_mols))

    admet = RDKitADMETPredictor().predict(final_mols)
    from rdkit import Chem

    df = pd.DataFrame(
        {
            "smiles": [Chem.MolToSmiles(m) if m else None for m in final_mols],
            "sa_score": sa_scores,
            "retro_steps": retro_steps,
            **{f"admet_{k}": v for k, v in admet.items()},
        }
    )
    st.dataframe(df, use_container_width=True)
    st.download_button("Download candidates (CSV)", df.to_csv(index=False), file_name="candidates.csv")
