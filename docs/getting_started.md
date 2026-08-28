# Getting Started

## Installation

```bash
conda env create -f environment.yml
conda activate pocketdiffugen
```

or, with pip:

```bash
pip install -e ".[dev]"
```

Run the test suite to confirm your install works — it needs no GPU, external binaries, or downloaded data:

```bash
pytest
```

## Optional external tools

| Tool | Enables | Install |
|---|---|---|
| AutoDock Vina | `VinaDocking` | https://vina.scripps.edu |
| GNINA | `GninaDocking` (CNN-rescored docking) | https://github.com/gnina/gnina |
| Open Babel | PDBQT preparation for docking | https://openbabel.org |
| fpocket | Ligand-free pocket detection | https://github.com/Discngine/fpocket |
| OpenMM + MDTraj + MDAnalysis | MD simulation & trajectory analysis | `pip install pocketdiffugen[md]` |

## Optional synthetic-accessibility backend

The default SA-score backend is a heuristic proxy (documented in `pocketdiffugen/synthesis/sa_score.py`). For the published Ertl & Schuffenhauer SAscore, install RDKit's Contrib `SA_Score` module:

```bash
git clone https://github.com/rdkit/rdkit.git
export PYTHONPATH="$PYTHONPATH:$(pwd)/rdkit/Contrib/SA_Score"
```

Or install [SYBA](https://github.com/lich-uct/syba) (`pip install syba`) for a learned alternative.

## Data

- **ChEMBL** (open, for unconditional pre-training): `python scripts/download_data.py --dataset chembl`
- **CrossDocked2020** (license-gated): `python scripts/download_data.py --dataset crossdocked2020` prints the real download instructions.
- **PDBbind** (registration-gated): `python scripts/download_data.py --dataset pdbbind` prints the real registration/download instructions.

After downloading either structure-conditioned dataset, preprocess it:

```bash
python scripts/preprocess_dataset.py --raw-dir data/raw/crossdocked2020 --out-dir data/processed/crossdocked2020
```

`scripts/preprocess_dataset.py` assumes one `receptor.pdb` + `ligand.sdf` per complex subdirectory — adapt `iter_complexes()` to your actual download's layout, since CrossDocked2020 and PDBbind each ship with their own conventions that have changed across releases.

## Training

```bash
python scripts/train_diffusion.py data=crossdocked2020 training.num_epochs=200
python scripts/finetune_rl.py training=rl_finetune +target_pdb=data/targets/AKT1.pdb +target_ligand_resname=STU
```

Both are [Hydra](https://hydra.cc) entry points — override any config value on the command line, e.g. `model.diffusion.hidden_dim=512`.

## Generation & analysis

```bash
pocketdiffugen generate --pdb target.pdb --checkpoint ckpt.pt --num-molecules 100 --out-sdf generated.sdf
pocketdiffugen analyze --sdf generated.sdf --out-dir analysis_runs/run1
pocketdiffugen report --sdf generated.sdf --properties-csv analysis_runs/run1/properties.csv --out report.html
```

Or the full pipeline in one command: `python scripts/run_pipeline.py --pdb ... --checkpoint ... --out-dir ...` (see the README's quickstart).

## Interfaces

```bash
streamlit run app/streamlit_app.py     # interactive web app
uvicorn app.api:app --reload            # REST API, docs at /docs
```
