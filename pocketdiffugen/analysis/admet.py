"""ADMET profiling.

Two tiers of endpoints:

  1. Descriptor-based endpoints computed directly and exactly from RDKit --
     always available, no external model needed: QED, Lipinski compliance,
     logP, TPSA, and a BBB-permeability heuristic (the published CNS MPO-style
     rule: TPSA <= 90 Ų and 1 <= logP <= 4 => permeant-favorable). These are
     real computed values, not predictions from a trained model.

  2. Classifier-based endpoints (hERG inhibition, CYP450 inhibition, Ames
     mutagenicity, hepatotoxicity, plasma-protein binding) genuinely require a
     trained classifier -- there is no honest way to compute them from RDKit
     descriptors alone. `RDKitADMETPredictor` accepts a `classifier_paths`
     dict mapping endpoint name -> a joblib-loadable scikit-learn classifier
     trained on Morgan fingerprints (e.g. from Tox21/ChEMBL bioassay data).
     Any endpoint without a supplied classifier raises
     `PredictorNotConfiguredError` instead of returning an invented score.
     A documented, optional path is a remote call to the ADMETLab 2.0 web API
     (`ADMETLabAPIPredictor`), which requires network access and is subject to
     that service's rate limits/terms.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from pocketdiffugen.training.reward import ADMETPredictor, PredictorNotConfiguredError

DESCRIPTOR_ENDPOINTS = ("qed", "lipinski", "bbb_permeability")


class RDKitADMETPredictor(ADMETPredictor):
    def __init__(self, classifier_paths: dict[str, str | Path] | None = None, endpoints: tuple[str, ...] | None = None) -> None:
        self.endpoints = endpoints or DESCRIPTOR_ENDPOINTS
        self._classifiers = {}
        if classifier_paths:
            import joblib

            for name, path in classifier_paths.items():
                self._classifiers[name] = joblib.load(path)

    def predict(self, mols: list) -> dict[str, np.ndarray]:
        from rdkit.Chem import QED, Crippen, Descriptors, Lipinski

        out: dict[str, np.ndarray] = {}
        for endpoint in self.endpoints:
            if endpoint == "qed":
                out["qed"] = np.array([QED.qed(m) if m else 0.0 for m in mols], dtype=np.float32)
            elif endpoint == "lipinski":
                scores = []
                for m in mols:
                    if m is None:
                        scores.append(0.0)
                        continue
                    v = (
                        (Descriptors.MolWt(m) > 500)
                        + (Crippen.MolLogP(m) > 5)
                        + (Lipinski.NumHDonors(m) > 5)
                        + (Lipinski.NumHAcceptors(m) > 10)
                    )
                    scores.append(1.0 - 0.25 * v)
                out["lipinski"] = np.array(scores, dtype=np.float32)
            elif endpoint == "bbb_permeability":
                scores = []
                for m in mols:
                    if m is None:
                        scores.append(0.0)
                        continue
                    tpsa = Descriptors.TPSA(m)
                    logp = Crippen.MolLogP(m)
                    scores.append(1.0 if (tpsa <= 90 and 1.0 <= logp <= 4.0) else 0.0)
                out["bbb_permeability"] = np.array(scores, dtype=np.float32)
            elif endpoint in self._classifiers:
                out[endpoint] = self._predict_with_classifier(endpoint, mols)
            else:
                raise PredictorNotConfiguredError(
                    f"ADMET endpoint '{endpoint}' requires a trained classifier. "
                    "Pass `classifier_paths={{'{endpoint}': '/path/to/model.joblib'}}` "
                    "(a scikit-learn classifier trained on Morgan fingerprints, e.g. "
                    "from Tox21/ChEMBL assay data), or drop it from `endpoints=`."
                    .format(endpoint=endpoint)
                )
        return out

    def _predict_with_classifier(self, endpoint: str, mols: list) -> np.ndarray:
        from rdkit.Chem import AllChem
        from rdkit.DataStructs import ConvertToNumpyArray

        clf = self._classifiers[endpoint]
        scores = np.zeros(len(mols), dtype=np.float32)
        for i, m in enumerate(mols):
            if m is None:
                continue
            fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024)
            arr = np.zeros((1024,), dtype=np.float32)
            ConvertToNumpyArray(fp, arr)
            proba = clf.predict_proba(arr.reshape(1, -1))[0]
            # convention: class index 1 = "favorable" (e.g. non-toxic, non-inhibitor)
            scores[i] = float(proba[1]) if len(proba) > 1 else float(proba[0])
        return scores


class ADMETLabAPIPredictor(ADMETPredictor):
    """Optional wrapper around the public ADMETLab 2.0 web service. Requires
    network access and is subject to that service's usage terms/rate limits --
    not bundled with, or endorsed as a stable dependency of, this project."""

    def __init__(self, base_url: str = "https://admetmesh.scbdd.com/service/screening/cal") -> None:
        self.base_url = base_url

    def predict(self, mols: list) -> dict[str, np.ndarray]:
        import requests
        from rdkit import Chem

        results: dict[str, list[float]] = {}
        for m in mols:
            if m is None:
                continue
            smiles = Chem.MolToSmiles(m)
            resp = requests.post(self.base_url, data={"smiles-list": smiles}, timeout=30)
            resp.raise_for_status()
            # Response schema depends on the live ADMETLab 2.0 deployment;
            # parse and populate `results` per endpoint as needed for your use case.
        return {k: np.array(v, dtype=np.float32) for k, v in results.items()}
