# Benchmarks

`scripts/benchmark.py` computes, for real, from molecules you supply:

- **Standard metrics** (MOSES-style): validity, uniqueness, novelty, internal diversity.
- **Drug-likeness**: mean QED, mean SA score, ADMET (QED/Lipinski/BBB-heuristic) pass rate.
- **PocketDiffuGEN-specific**: synthesizability pass rate (SAscore < threshold *and* a retrosynthetic route ≤ N steps found, via `SynthesisPlanner`), scaffold novelty vs. a reference set.

It does **not** compute Vina/GNINA docking scores or FEP binding free energies — those require the target's receptor structure plus a real Vina/GNINA install (docking) or a full OpenFE/SOMD run per molecule (FEP), which is out of scope for a single aggregation script. Run `pocketdiffugen.analysis.docking` separately and merge the results into the output table if you need them.

## Running a comparison

```bash
python scripts/benchmark.py \
  --method pocketdiffugen generated/akt1_pocketdiffugen.sdf \
  --method druggen generated/akt1_druggen.sdf \
  --method pocket2mol generated/akt1_pocket2mol.sdf \
  --reference data/processed/crossdocked2020/train_ligands.sdf \
  --out benchmark_results.csv
```

Each `--method` is a name plus an SDF of that method's generated molecules for the same target. To compare against DrugGEN, Pocket2Mol, or TargetDiff, generate (or obtain) their output molecules using their own repositories for the same target/pocket, then point this script at the resulting SDFs.

## Why there's no results table here

This repository ships architecture and tooling, not a completed research campaign. A results table would require:

1. Downloading and preprocessing CrossDocked2020/PDBbind (license/registration-gated, tens of GB).
2. GPU training of the diffusion model (realistically days of wall-clock time) for at least the three example targets (AKT1, CDK2, DRD2).
3. Running the actual baseline methods (DrugGEN, Pocket2Mol, TargetDiff) on the same targets, from their own repositories.
4. Real docking (Vina/GNINA) and, ideally, MD/FEP runs for the free-energy comparisons.

None of that can be done inside a documentation/code-scaffolding pass. Once you've run your own training and generation, `scripts/benchmark.py` gives you the real table — fill this page in with your own results rather than trusting any numbers that aren't reproducible from the SDFs you generated.
