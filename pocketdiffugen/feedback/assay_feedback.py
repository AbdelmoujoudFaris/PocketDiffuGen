"""Experimental feedback loop: users record real assay results (IC50,
toxicity flags, solubility) for molecules PocketDiffuGEN generated, and those
records incrementally (re-)train a small surrogate model. That surrogate can
then be plugged into `CompositeReward` (as its `binding_affinity_predictor`)
for the *next* RL fine-tuning batch -- closing the loop between wet-lab data
and the reward the generator is optimizing against.

This module makes no claims about a "pretrained" surrogate: `SurrogateAffinityModel`
starts untrained and `predict()` raises until `fit()` has been called on at
least a handful of real records, so a caller can never silently get a
score from an unfit model.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from pocketdiffugen.training.reward import BindingAffinityPredictor, PredictorNotConfiguredError


@dataclass
class AssayRecord:
    smiles: str
    ic50_nM: float | None = None
    tox_flag: bool | None = None
    solubility_logS: float | None = None
    target: str | None = None
    recorded_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    notes: str = ""


class AssayFeedbackStore:
    """Append-only JSONL store of experimental results, one line per record."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, record: AssayRecord) -> None:
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(record)) + "\n")

    def load_all(self) -> list[AssayRecord]:
        if not self.path.exists():
            return []
        records = []
        with open(self.path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(AssayRecord(**json.loads(line)))
        return records


class SurrogateAffinityModel(BindingAffinityPredictor):
    """RandomForest-on-Morgan-fingerprints surrogate for pIC50, trainable on
    accumulated `AssayRecord`s. Implements `BindingAffinityPredictor` so it can
    be plugged directly into `CompositeReward` once fit.
    """

    def __init__(self, n_estimators: int = 200, min_records_to_fit: int = 8, random_state: int = 0) -> None:
        self.n_estimators = n_estimators
        self.min_records_to_fit = min_records_to_fit
        self.random_state = random_state
        self._model = None

    @staticmethod
    def _fingerprint(smiles: str) -> np.ndarray | None:
        from rdkit import Chem
        from rdkit.Chem import AllChem
        from rdkit.DataStructs import ConvertToNumpyArray

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)
        arr = np.zeros((1024,), dtype=np.float32)
        ConvertToNumpyArray(fp, arr)
        return arr

    def fit(self, records: list[AssayRecord]) -> dict:
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.model_selection import KFold, cross_val_score

        usable = [r for r in records if r.ic50_nM is not None and r.ic50_nM > 0]
        if len(usable) < self.min_records_to_fit:
            raise ValueError(
                f"Only {len(usable)} usable IC50 records (need >= {self.min_records_to_fit}) "
                "to fit the surrogate. Add more assay results via AssayFeedbackStore.add()."
            )

        X, y = [], []
        for r in usable:
            fp = self._fingerprint(r.smiles)
            if fp is None:
                continue
            X.append(fp)
            y.append(-np.log10(r.ic50_nM * 1e-9))  # pIC50
        X, y = np.stack(X), np.array(y, dtype=np.float32)

        model = RandomForestRegressor(n_estimators=self.n_estimators, random_state=self.random_state)
        cv = KFold(n_splits=min(5, len(y)), shuffle=True, random_state=self.random_state)
        cv_r2 = cross_val_score(model, X, y, cv=cv, scoring="r2")
        model.fit(X, y)
        self._model = model
        return {"n_records": len(y), "cv_r2_mean": float(cv_r2.mean()), "cv_r2_std": float(cv_r2.std())}

    def predict(self, mols: list, pocket_pdb_path: str | None = None) -> np.ndarray:
        from rdkit import Chem

        if self._model is None:
            raise PredictorNotConfiguredError(
                "SurrogateAffinityModel has not been fit yet. Call `.fit(records)` "
                "with real assay data from AssayFeedbackStore first -- this "
                "surrogate never returns a score from an untrained model."
            )
        X, valid_idx = [], []
        for i, m in enumerate(mols):
            if m is None:
                continue
            fp = self._fingerprint(Chem.MolToSmiles(m))
            if fp is not None:
                X.append(fp)
                valid_idx.append(i)

        scores = np.zeros(len(mols), dtype=np.float32)
        if X:
            preds = self._model.predict(np.stack(X))
            # rescale predicted pIC50 (typically ~3-10) onto a [0, 1] reward
            normalized = np.clip((preds - 3.0) / 7.0, 0.0, 1.0)
            for idx, val in zip(valid_idx, normalized):
                scores[idx] = val
        return scores
