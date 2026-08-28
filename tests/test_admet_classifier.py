import joblib
import numpy as np
from rdkit import Chem
from sklearn.linear_model import LogisticRegression

from pocketdiffugen.analysis.admet import RDKitADMETPredictor


def test_configured_classifier_endpoint_runs(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.integers(0, 2, size=(30, 1024)).astype(np.float32)
    y = rng.integers(0, 2, size=30)
    clf = LogisticRegression(max_iter=200).fit(X, y)

    model_path = tmp_path / "herg.joblib"
    joblib.dump(clf, model_path)

    predictor = RDKitADMETPredictor(classifier_paths={"herg": model_path}, endpoints=("herg",))
    mols = [Chem.MolFromSmiles("CCO"), None, Chem.MolFromSmiles("c1ccccc1")]
    result = predictor.predict(mols)

    assert "herg" in result
    assert result["herg"].shape == (3,)
    assert result["herg"][1] == 0.0  # None molecule scores 0
    assert ((result["herg"] >= 0) & (result["herg"] <= 1)).all()
