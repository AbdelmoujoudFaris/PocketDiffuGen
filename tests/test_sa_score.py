from rdkit import Chem

from pocketdiffugen.synthesis.sa_score import SAScorer


def test_none_molecule_gets_worst_score():
    scorer = SAScorer(backend="heuristic")
    assert scorer.score(None) == 10.0


def test_heuristic_score_in_range(benzamide_mol):
    scorer = SAScorer(backend="heuristic")
    score = scorer.score(benzamide_mol)
    assert 1.0 <= score <= 10.0


def test_batch_score_matches_individual(benzamide_mol):
    scorer = SAScorer(backend="heuristic")
    mols = [benzamide_mol, None]
    batch = scorer.batch_score(mols)
    assert batch[0] == scorer.score(benzamide_mol)
    assert batch[1] == 10.0


def test_more_complex_molecule_scores_worse_than_simple_one():
    scorer = SAScorer(backend="heuristic")
    simple = Chem.MolFromSmiles("CCO")
    # a 12-membered macrocyclic lactone: clearly more complex than ethanol
    complex_mol = Chem.MolFromSmiles("O=C1CCCCCCCCCCC1")
    assert complex_mol is not None
    assert scorer.score(complex_mol) > scorer.score(simple)
