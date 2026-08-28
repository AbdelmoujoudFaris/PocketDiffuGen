import numpy as np
import pytest
from rdkit import Chem

from pocketdiffugen.training.reward import (
    CompositeReward,
    PredictorNotConfiguredError,
    RewardWeights,
    internal_diversity_penalty,
    lipinski_reward,
    logp_window_reward,
    pareto_front_ranks,
    qed_reward,
)


@pytest.fixture
def mols():
    return [Chem.MolFromSmiles(s) for s in ["CCO", "c1ccccc1", "CC(=O)Nc1ccc(O)cc1"]]  # ethanol, benzene, paracetamol


def test_qed_reward_in_unit_range(mols):
    scores = qed_reward(mols)
    assert scores.shape == (3,)
    assert np.all((scores >= 0) & (scores <= 1))


def test_lipinski_reward_perfect_for_small_molecules(mols):
    scores = lipinski_reward(mols)
    assert np.all(scores == 1.0)  # all three are well within Ro5


def test_lipinski_reward_handles_none():
    scores = lipinski_reward([None])
    assert scores[0] == 0.0


def test_logp_window_reward_range(mols):
    scores = logp_window_reward(mols)
    assert np.all((scores >= 0) & (scores <= 1))


def test_internal_diversity_penalty_identical_molecules_score_low():
    same = [Chem.MolFromSmiles("CCO")] * 3
    scores = internal_diversity_penalty(same)
    assert np.allclose(scores, 0.0, atol=1e-6)


def test_composite_reward_weighted_sum(mols):
    from pocketdiffugen.synthesis.sa_score import SAScorer

    weights = RewardWeights(qed=1.0, lipinski=0.0, logp_window=0.0, diversity=0.0, synthetic_accessibility=1.0)
    reward_fn = CompositeReward(weights=weights, sa_scorer=SAScorer())
    components = reward_fn(mols)
    assert "total" in components
    assert components["total"].shape == (3,)


def test_composite_reward_raises_without_configured_predictor(mols):
    weights = RewardWeights(qed=0.0, lipinski=0.0, logp_window=0.0, diversity=0.0, synthetic_accessibility=0.0, binding_affinity=1.0)
    reward_fn = CompositeReward(weights=weights)
    with pytest.raises(PredictorNotConfiguredError):
        reward_fn(mols, pocket_pdb_path="dummy.pdb")


def test_pareto_front_ranks_dominance():
    # point 0 dominates point 1 on both objectives; point 2 is non-dominated
    objectives = np.array([[1.0, 1.0], [0.5, 0.5], [0.2, 1.5]])
    ranks = pareto_front_ranks(objectives)
    assert ranks[0] == 0
    assert ranks[2] == 0
    assert ranks[1] == 1
