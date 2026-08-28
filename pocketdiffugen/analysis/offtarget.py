"""Off-target screening against a panel of common anti-targets.

Implemented as ligand-based similarity search (SEA-style): given a local
reference set of {anti-target name -> [known-ligand SMILES]}, flag a
generated molecule as a potential off-target hit if its Tanimoto similarity
(Morgan fingerprints) to any known ligand of that anti-target exceeds
`similarity_threshold`. This is a real, offline, reproducible computation
(no external service needed) but is a coarse proxy for true polypharmacology
prediction -- it will miss target hits with genuinely novel chemotypes and
can false-positive on scaffold-sharing but pharmacologically distinct
compounds. For a stronger signal, point `SwissTargetPredictionAPI` at the
real web service instead (requires network access).
"""
from __future__ import annotations

import json
from pathlib import Path


class OffTargetPanel:
    def __init__(self, reference_ligands: dict[str, list[str]], similarity_threshold: float = 0.4) -> None:
        """`reference_ligands`: {anti_target_name: [SMILES, ...]} for (ideally)
        50+ common anti-targets (e.g. hERG, 5-HT2B, adrenergic/muscarinic/
        dopaminergic receptors, COX-1/2, ...). No such panel ships with this
        repo by default -- populate it from ChEMBL bioactivity data for the
        targets relevant to your program; see docs/getting_started.md."""
        self.similarity_threshold = similarity_threshold
        self._fps: dict[str, list] = {}
        self._build_fingerprints(reference_ligands)

    @classmethod
    def from_json(cls, path: str | Path, similarity_threshold: float = 0.4) -> OffTargetPanel:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return cls(data, similarity_threshold=similarity_threshold)

    def _build_fingerprints(self, reference_ligands: dict[str, list[str]]) -> None:
        from rdkit import Chem
        from rdkit.Chem import AllChem

        for target, smiles_list in reference_ligands.items():
            fps = []
            for smi in smiles_list:
                mol = Chem.MolFromSmiles(smi)
                if mol is not None:
                    fps.append(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048))
            self._fps[target] = fps

    def screen(self, mol) -> dict[str, float]:
        """Returns {anti_target_name: max_similarity} for every panel target."""
        from rdkit import DataStructs
        from rdkit.Chem import AllChem

        if mol is None or not self._fps:
            return {t: 0.0 for t in self._fps}
        query_fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
        result = {}
        for target, fps in self._fps.items():
            if not fps:
                result[target] = 0.0
                continue
            sims = DataStructs.BulkTanimotoSimilarity(query_fp, fps)
            result[target] = float(max(sims))
        return result

    def flag_hits(self, mol) -> list[str]:
        sims = self.screen(mol)
        return [t for t, s in sims.items() if s >= self.similarity_threshold]

    def batch_flag(self, mols: list) -> list[list[str]]:
        return [self.flag_hits(m) for m in mols]


class SwissTargetPredictionAPI:
    """Optional wrapper around the real SwissTargetPrediction web service.
    Requires network access; subject to that service's usage terms."""

    def __init__(self, base_url: str = "http://www.swisstargetprediction.ch/api") -> None:
        self.base_url = base_url

    def predict(self, smiles: str, organism: str = "Homo_sapiens") -> list[dict]:
        import requests

        resp = requests.post(f"{self.base_url}/predict", data={"smiles": smiles, "organism": organism}, timeout=60)
        resp.raise_for_status()
        return resp.json()
