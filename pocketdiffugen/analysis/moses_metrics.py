"""MOSES-style distribution/quality metrics for generated molecule sets:
validity, uniqueness, novelty (vs. a reference/training set), and internal
diversity. All computed directly from RDKit -- no external service or
pretrained classifier needed, so these numbers are always real for whatever
molecules you pass in (never a stand-in for a benchmark run we haven't done).
"""
from __future__ import annotations

import numpy as np


def compute_moses_metrics(mols_or_smiles: list, reference_smiles: list[str] | None = None) -> dict:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem

    canon = []
    for m in mols_or_smiles:
        mol = Chem.MolFromSmiles(m) if isinstance(m, str) else m
        if mol is None:
            continue
        try:
            canon.append(Chem.MolToSmiles(mol))
        except Exception:  # noqa: BLE001
            continue

    n_generated = len(mols_or_smiles)
    n_valid = len(canon)
    validity = n_valid / n_generated if n_generated else 0.0

    unique_smiles = set(canon)
    uniqueness = len(unique_smiles) / n_valid if n_valid else 0.0

    novelty = None
    if reference_smiles is not None:
        ref_canon = set()
        for s in reference_smiles:
            m = Chem.MolFromSmiles(s)
            if m is not None:
                ref_canon.add(Chem.MolToSmiles(m))
        novel = [s for s in unique_smiles if s not in ref_canon]
        novelty = len(novel) / len(unique_smiles) if unique_smiles else 0.0

    fps = []
    for s in unique_smiles:
        mol = Chem.MolFromSmiles(s)
        fps.append(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048))

    if len(fps) >= 2:
        sims = []
        for i in range(len(fps)):
            batch_sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :])
            sims.extend(batch_sims)
        internal_diversity = 1.0 - float(np.mean(sims)) if sims else 1.0
    else:
        internal_diversity = 1.0 if len(fps) == 1 else 0.0

    return {
        "n_generated": n_generated,
        "n_valid": n_valid,
        "validity": validity,
        "uniqueness": uniqueness,
        "novelty": novelty,
        "internal_diversity": internal_diversity,
    }
