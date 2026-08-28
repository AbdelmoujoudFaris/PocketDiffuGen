"""Benchmark comparison across generation methods (PocketDiffuGEN vs. any
baseline, e.g. DrugGEN, Pocket2Mol, TargetDiff) on standard + PocketDiffuGEN-
specific metrics.

This script computes every metric for real, from the molecules you actually
supply -- it never fills in a number it hasn't computed. Comparing against
DrugGEN/Pocket2Mol/TargetDiff requires you to generate (or obtain) their
output molecules for the same targets separately (their own repos/papers)
and pass those SDFs via `--baseline`.

    python scripts/benchmark.py \\
        --method pocketdiffugen generated/akt1_pocketdiffugen.sdf \\
        --method druggen generated/akt1_druggen.sdf \\
        --reference data/processed/crossdocked2020/train_ligands.sdf \\
        --out benchmark_results.csv
"""
from __future__ import annotations

import argparse
import logging

import pandas as pd

from pocketdiffugen.analysis.admet import RDKitADMETPredictor
from pocketdiffugen.analysis.moses_metrics import compute_moses_metrics
from pocketdiffugen.analysis.novelty import scaffold_novelty
from pocketdiffugen.synthesis.planner import SynthesisPlanner
from pocketdiffugen.synthesis.retrosynthesis import HeuristicRetrosynthesisEngine
from pocketdiffugen.synthesis.sa_score import SAScorer
from pocketdiffugen.utils.chem import mols_from_sdf

logger = logging.getLogger(__name__)


def benchmark_one_method(name: str, sdf_path: str, reference_mols: list | None, sa_threshold: float, max_retro_steps: int) -> dict:
    mols = mols_from_sdf(sdf_path)
    moses = compute_moses_metrics(mols, [m for m in _to_smiles(reference_mols)] if reference_mols else None)

    valid_mols = [m for m in mols if m is not None]
    sa_scores = SAScorer().batch_score(valid_mols)
    admet = RDKitADMETPredictor().predict(valid_mols)

    planner = SynthesisPlanner(
        retro_engine=HeuristicRetrosynthesisEngine(), sa_scorer=SAScorer(),
        sa_threshold=sa_threshold, max_steps=max_retro_steps,
    )
    accepted, _rejected = planner.filter_candidates(valid_mols)
    synthesizability_pass_rate = len(accepted) / len(valid_mols) if valid_mols else 0.0

    admet_pass_rate = float((admet["qed"] > 0.5).mean()) if len(admet.get("qed", [])) else 0.0

    row = {
        "method": name,
        "n_generated": moses["n_generated"],
        "validity": moses["validity"],
        "uniqueness": moses["uniqueness"],
        "novelty": moses["novelty"],
        "internal_diversity": moses["internal_diversity"],
        "mean_qed": float(admet["qed"].mean()) if len(admet.get("qed", [])) else None,
        "mean_sa_score": float(sa_scores.mean()) if len(sa_scores) else None,
        "synthesizability_pass_rate": synthesizability_pass_rate,
        "admet_qed_pass_rate": admet_pass_rate,
    }
    if reference_mols:
        row["scaffold_novelty_fraction"] = scaffold_novelty(valid_mols, reference_mols)["scaffold_novelty_fraction"]

    # Vina/GNINA docking score and FEP score are intentionally NOT computed
    # here: they require the target's receptor structure, a real Vina/GNINA
    # install, and (for FEP) a full OpenFE/SOMD run per molecule. Add them
    # via `pocketdiffugen.analysis.docking` / a dedicated FEP script and merge
    # into this table -- we do not report a placeholder for either.
    return row


def _to_smiles(mols):
    from rdkit import Chem

    for m in mols:
        if m is not None:
            yield Chem.MolToSmiles(m)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", nargs=2, action="append", metavar=("NAME", "SDF"), required=True,
                         help="Repeatable: a method name and its generated-molecules SDF.")
    parser.add_argument("--reference", default=None, help="SDF of reference/training molecules for novelty.")
    parser.add_argument("--sa-threshold", type=float, default=4.5)
    parser.add_argument("--max-retro-steps", type=int, default=5)
    parser.add_argument("--out", default="benchmark_results.csv")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    reference_mols = mols_from_sdf(args.reference) if args.reference else None

    rows = []
    for name, sdf_path in args.method:
        logger.info("Benchmarking method '%s' from %s", name, sdf_path)
        rows.append(benchmark_one_method(name, sdf_path, reference_mols, args.sa_threshold, args.max_retro_steps))

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(df.to_string(index=False))
    logger.info("Wrote %s", args.out)


if __name__ == "__main__":
    main()
