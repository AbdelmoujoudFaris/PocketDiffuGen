import pytest
from rdkit import Chem

from pocketdiffugen.feedback.assay_feedback import (
    AssayFeedbackStore,
    AssayRecord,
    SurrogateAffinityModel,
)
from pocketdiffugen.training.reward import PredictorNotConfiguredError

SMILES_POOL = [
    "CCO", "CCN", "CCC", "CCCC", "CCCCC", "CCCCCC", "c1ccccc1", "Cc1ccccc1",
    "CC(=O)O", "CC(=O)N",
]


def test_store_round_trip(tmp_path):
    store = AssayFeedbackStore(tmp_path / "assays.jsonl")
    store.add(AssayRecord(smiles="CCO", ic50_nM=150.0, target="AKT1"))
    store.add(AssayRecord(smiles="CCN", ic50_nM=80.0, target="AKT1"))
    records = store.load_all()
    assert len(records) == 2
    assert records[0].smiles == "CCO"
    assert records[1].ic50_nM == 80.0


def test_predict_before_fit_raises():
    model = SurrogateAffinityModel()
    mols = [Chem.MolFromSmiles("CCO")]
    with pytest.raises(PredictorNotConfiguredError):
        model.predict(mols)


def test_fit_requires_minimum_records():
    model = SurrogateAffinityModel(min_records_to_fit=5)
    records = [AssayRecord(smiles=s, ic50_nM=100.0) for s in SMILES_POOL[:3]]
    with pytest.raises(ValueError):
        model.fit(records)


def test_fit_and_predict_roundtrip():
    model = SurrogateAffinityModel(min_records_to_fit=5, n_estimators=10)
    records = [
        AssayRecord(smiles=s, ic50_nM=float(10 * (i + 1)))
        for i, s in enumerate(SMILES_POOL)
    ]
    stats = model.fit(records)
    assert stats["n_records"] == len(SMILES_POOL)

    mols = [Chem.MolFromSmiles("CCO"), None, Chem.MolFromSmiles("c1ccccc1")]
    scores = model.predict(mols)
    assert scores.shape == (3,)
    assert scores[1] == 0.0  # None molecule always scores 0
    assert (scores >= 0).all() and (scores <= 1).all()
