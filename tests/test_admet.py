import pytest
from rdkit import Chem

from pocketdiffugen.analysis.admet import RDKitADMETPredictor
from pocketdiffugen.training.reward import PredictorNotConfiguredError


@pytest.fixture
def mols():
    return [Chem.MolFromSmiles("CCO"), Chem.MolFromSmiles("CC(=O)Nc1ccc(O)cc1")]


def test_descriptor_endpoints_computed(mols):
    predictor = RDKitADMETPredictor()  # defaults to descriptor-only endpoints
    result = predictor.predict(mols)
    assert set(result.keys()) == {"qed", "lipinski", "bbb_permeability"}
    for arr in result.values():
        assert arr.shape == (2,)


def test_unconfigured_classifier_endpoint_raises(mols):
    predictor = RDKitADMETPredictor(endpoints=("herg",))
    with pytest.raises(PredictorNotConfiguredError):
        predictor.predict(mols)


def test_none_molecule_gets_zero_scores():
    predictor = RDKitADMETPredictor()
    result = predictor.predict([None])
    assert result["qed"][0] == 0.0
    assert result["lipinski"][0] == 0.0
