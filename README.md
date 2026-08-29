# PocketDiffuGEN

**3D pocket-conditioned equivariant diffusion for target-specific de novo drug design**, with a closed-loop synthesis-feasibility planner and a comprehensive preclinical analysis pipeline.

PocketDiffuGEN generates ligands *inside a protein's 3D binding pocket* using an E(3)-equivariant diffusion model, rather than generating flat 2D molecular graphs and hoping they fit. Every candidate that survives generation is checked for synthetic accessibility and given a concrete proposed synthesis route *before* it is ranked, and an automated analysis suite (docking, ADMET, novelty, scaffold analysis, MOSES metrics) produces a single self-contained HTML report per run.

> **Status: research scaffold, not a trained product.** This repository contains a complete, tested, real implementation of every architectural component described below. It does **not** ship pre-trained model checkpoints, and it does **not** include benchmark numbers against DrugGEN/Pocket2Mol/TargetDiff — producing either requires downloading CrossDocked2020/PDBbind, GPU-hours of training, and (for MD/FEP) real compute time that this repository cannot fabricate on your behalf. See [Honesty notes](#honesty-notes-what-is-and-isnt-here) below for the precise line between "implemented" and "needs your compute."

---

## Why not just another graph GAN?

[DrugGEN](https://github.com/HUBioDataLab/DrugGEN) generates 2D molecular graphs with a graph-transformer GAN and scores them afterward against a target. PocketDiffuGEN changes the generative process itself:

| | DrugGEN | PocketDiffuGEN |
|---|---|---|
| Generative model | 2D graph-transformer GAN | 3D E(3)-equivariant diffusion (EDM/DiffSBDD-style) |
| Conditioning | Post-hoc scoring against a target | Native: pocket structure conditions every denoising step |
| Controllability | None | Classifier-free guidance (tunable guidance strength) |
| Optimization | Fixed generator | RL fine-tuning (REINFORCE/PPO, DDPO-style) against a composite, user-weighted reward |
| Synthesis feasibility | Not addressed | `SynthesisPlanner`: SAscore + retrosynthetic route required *before* a candidate is kept |
| Experimental feedback | None | `AssayFeedbackStore` + `SurrogateAffinityModel`: real IC50 data retrains the reward for the next RL batch |
| Analysis | Docking + MD + DEEPScreen | Docking (Vina/GNINA) + MD (OpenMM) + ADMET + off-target panel + patent/scaffold novelty + chemical-space UMAP + one HTML report |

---

## Architecture

```mermaid
flowchart TB
    subgraph Input
        PDB[Protein structure<br/>PDB / AlphaFold model]
    end

    PDB --> PD[Pocket detection<br/>Co-crystal cutoff or fpocket]
    PD --> FEAT[Pocket featurization<br/>Atom type + residue type + ESM-2 embeddings]
    FEAT --> PE[PocketEncoder<br/>EGNN + E(3)-invariant readout]

    PE -->|Pocket context h, x| DIFF[EquivariantDiffusionModel<br/>EGNN denoiser + classifier-free guidance]
    NOISE[Gaussian noise<br/>Atom types + 3D coordinates] --> DIFF

    DIFF -->|T reverse-diffusion steps| SAMPLER[DiffusionSampler]
    SAMPLER --> DECODE[decode_to_mols<br/>RDKit bond perception]

    DECODE --> PLANNER[SynthesisPlanner<br/>SA Score + retrosynthesis ≤ 5 steps]
    PLANNER -->|Accepted| ANALYSIS[Analysis suite]
    PLANNER -->|Rejected| DROP[Discarded]

    ANALYSIS --> DOCK[Docking<br/>Vina / GNINA]
    ANALYSIS --> ADMET[ADMET + off-target panel]
    ANALYSIS --> NOV[Scaffold + patent novelty]
    ANALYSIS --> REPORT[Self-contained HTML report]

    ASSAY[Experimental assay results<br/>IC50 / toxicity / solubility] --> SURR[SurrogateAffinityModel]
    SURR -->|Reward-weight update| RL[RL fine-tuning<br/>REINFORCE / PPO / DDPO-style]
    RL -.->|Parameter updates| DIFF

    REPORT -.->|Top candidates tested experimentally| ASSAY
```

**Reverse-diffusion sampling and RL fine-tuning, in detail:**

```mermaid
sequenceDiagram
    participant U as User
    participant S as DiffusionSampler
    participant M as EquivariantDiffusionModel
    participant D as decode_to_mols
    participant R as CompositeReward
    participant F as ReinforceFineTuner

    U->>S: sample(pocket_h, pocket_x, num_ligand_atoms)
    loop T reverse steps
        S->>M: eps_h, eps_x, eps_c = model(z_t, t, pocket)
        M-->>S: classifier-free guidance (cond + uncond)
        S->>S: posterior mean/var -> sample z_{t-1}
    end
    S-->>D: final atom types + coordinates
    D-->>U: RDKit Mol (or None if undecodable)

    Note over F: RL fine-tuning loop (frozen rollout, then re-scored)
    F->>S: sample(..., record_states=True) [no grad]
    S-->>F: full frozen trajectory z_T..z_0
    F->>D: decode(z_0)
    F->>R: reward(mols)
    R-->>F: composite reward per molecule
    F->>S: score_trajectory(frozen trajectory) [with grad]
    S-->>F: log p_theta(z_{t-1}|z_t) under current params
    F->>F: REINFORCE/PPO gradient step on log-prob * advantage
```

---

## Repository structure

```
PocketDiffuGEN/
├── configs/                  # Hydra configs (model, data, training, analysis)
├── pocketdiffugen/
│   ├── models/                # EGNN, PocketEncoder, EquivariantDiffusionModel, CFG
│   ├── data/                  # Featurization, pocket detection, datasets, augmentation
│   ├── training/               # Diffusion pre-training loop, composite reward, RL fine-tuning
│   ├── generation/             # Reverse-diffusion sampler, batch generation, decoding
│   ├── analysis/               # Docking, MD, ADMET, novelty/scaffold, off-target, reporting
│   ├── synthesis/               # SynthesisPlanner, retrosynthesis engines, SA/SYBA scoring
│   ├── feedback/                # Experimental assay feedback loop + surrogate model
│   ├── utils/                    # Shared RDKit/Biopython I/O helpers
│   └── cli.py                    # `pocketdiffugen` command-line interface
├── scripts/                   # train_diffusion.py, finetune_rl.py, preprocess_dataset.py,
│                               # download_data.py, run_pipeline.py, benchmark.py
├── app/                        # Streamlit app + FastAPI REST API
├── tests/                      # pytest suite (86% coverage of implemented code)
├── docs/                       # MkDocs site
└── configs/                   # Hydra configuration tree
```

---

## Installation

```bash
# conda (recommended: pulls in the right PyTorch CUDA build)
conda env create -f environment.yml
conda activate pocketdiffugen

# or pip
pip install -e ".[dev]"
# add the `md` extra for OpenMM/MDTraj/MDAnalysis-based MD analysis:
pip install -e ".[md]"
```

External tools used by parts of the analysis suite (installed separately, not Python packages):

| Tool | Used by | Install |
|---|---|---|
| AutoDock Vina | `analysis.docking.VinaDocking` | https://vina.scripps.edu |
| GNINA | `analysis.docking.GninaDocking` | https://github.com/gnina/gnina |
| Open Babel | ligand/receptor PDBQT prep | https://openbabel.org |
| fpocket | ligand-free pocket detection | https://github.com/Discngine/fpocket |

## Quickstart: run the tests

```bash
pytest
```

This runs the full unit-test suite against the real code — no GPU, external binaries, or downloaded data required. It's the fastest way to confirm your environment works before touching training or generation.

## Quickstart: end-to-end pipeline

Once you have (a) a trained checkpoint and (b) a target PDB with a co-crystallized reference ligand (for pocket detection):

```bash
python scripts/run_pipeline.py \
  --pdb data/targets/AKT1.pdb \
  --checkpoint checkpoints/diffusion/akt1.pt \
  --ligand-resname STU \
  --num-molecules 200 \
  --out-dir analysis_runs/akt1_run1
```

This generates candidates, filters them through `SynthesisPlanner` (SAscore < 4.5, retro route ≤ 5 steps), runs the RDKit-native analysis suite, and writes `analysis_runs/akt1_run1/report.html` — one portable file with structures, property distributions, and top-10 ranked candidates.

The `pocketdiffugen` CLI, Streamlit app (`streamlit run app/streamlit_app.py`), and FastAPI service (`uvicorn app.api:app`) wrap the same pieces for interactive/programmatic use.

## Training your own model

```bash
# 1. Get data
python scripts/download_data.py --dataset chembl --out data/raw/chembl_smiles.txt   # open, auto-downloaded
python scripts/download_data.py --dataset crossdocked2020                            # prints instructions (license-gated)
python scripts/download_data.py --dataset pdbbind                                    # prints instructions (registration-gated)

# 2. Preprocess into pocket/ligand graphs
python scripts/preprocess_dataset.py --raw-dir data/raw/crossdocked2020 --out-dir data/processed/crossdocked2020

# 3. Pre-train the diffusion model (Hydra config)
python scripts/train_diffusion.py data=crossdocked2020 training.num_epochs=200

# 4. RL fine-tune against a target-specific composite reward
python scripts/finetune_rl.py training=rl_finetune +target_pdb=data/targets/AKT1.pdb +target_ligand_resname=STU
```

Every stage here is real, runnable code — but pre-training on CrossDocked2020 needs a GPU and, realistically, days of wall-clock time. This repo does not ship the result of that run.

## Closed-loop synthesis & assay feedback

```python
from pocketdiffugen.feedback import AssayFeedbackStore, AssayRecord, SurrogateAffinityModel

store = AssayFeedbackStore("data/assays/akt1.jsonl")
store.add(AssayRecord(smiles="CCOc1ccccc1...", ic50_nM=42.0, target="AKT1"))
# ... add more real results as they come back from the wet lab ...

surrogate = SurrogateAffinityModel(min_records_to_fit=8)
stats = surrogate.fit(store.load_all())   # raises until you have enough real records
print(stats)  # {"n_records": ..., "cv_r2_mean": ..., "cv_r2_std": ...}

# Plug the now-trained surrogate into the reward for the next RL fine-tuning batch:
from pocketdiffugen.training.reward import CompositeReward, RewardWeights
reward_fn = CompositeReward(
    weights=RewardWeights(binding_affinity=1.0, qed=0.5, synthetic_accessibility=1.0),
    binding_affinity_predictor=surrogate,
)
```

## Honesty notes: what is, and isn't, here

- **Implemented and tested (86% coverage, 88 passing tests):** EGNN layers with a verified rotation/translation equivariance test, the full continuous-time diffusion process and reverse sampler with classifier-free guidance, DDPO-style trajectory re-scoring for RL fine-tuning, the composite multi-objective reward (RDKit-exact components; learned components raise a clear error until configured), the heuristic retrosynthesis engine and `SynthesisPlanner`, the assay feedback loop and surrogate model, MOSES metrics, scaffold/novelty analysis, RDKit-descriptor ADMET, and the HTML report generator.
- **Real wrappers around external tools, untested end-to-end here (no binaries in this environment):** AutoDock Vina / GNINA docking, OpenMM-based MD + MM-GBSA, `fpocket`. These call the real tool via subprocess/API and raise a clear, actionable error if it isn't installed — they are not mocked or stubbed to return fake numbers.
- **Requires your own trained model / API key / data before it will return a score:** the binding-affinity RL objective (until you fit `SurrogateAffinityModel` or plug in a GNINA/EquiBind model), most ADMET endpoints beyond QED/Lipinski/BBB heuristic (until you supply a trained classifier), IBM RXN / ASKCOS retrosynthesis, SureChEMBL patent search, SwissTargetPrediction, MolPort catalog lookup.
- **Not included:** pre-trained checkpoints for AKT1/CDK2/DRD2, and a filled-in benchmark table against DrugGEN/Pocket2Mol/TargetDiff. `scripts/benchmark.py` computes every metric for real from SDFs you supply — use it once you (or a baseline's own repo) have generated molecules to compare.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT — see [LICENSE](LICENSE).
