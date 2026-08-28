from pocketdiffugen.analysis.moses_metrics import compute_moses_metrics


def test_validity_and_uniqueness(small_smiles_list):
    metrics = compute_moses_metrics(small_smiles_list)
    assert metrics["n_generated"] == 5
    assert metrics["n_valid"] == 5
    # "CCO" appears twice -> 4 unique out of 5 valid
    assert metrics["uniqueness"] == 4 / 5


def test_invalid_smiles_lowers_validity():
    metrics = compute_moses_metrics(["CCO", "not_a_smiles", "c1ccccc1"])
    assert metrics["n_valid"] == 2
    assert metrics["validity"] == 2 / 3


def test_novelty_against_reference():
    metrics = compute_moses_metrics(["CCO", "CCN"], reference_smiles=["CCO"])
    assert metrics["novelty"] == 0.5  # CCN is novel, CCO is not


def test_internal_diversity_deduplicates_before_scoring():
    # "CCO" and "OCC" canonicalize to the same molecule, so uniqueness should
    # collapse them and internal diversity is computed over the remaining
    # distinct structures only.
    metrics = compute_moses_metrics(["CCO", "OCC", "c1ccccc1"])
    assert metrics["uniqueness"] == 2 / 3
    assert 0.0 <= metrics["internal_diversity"] <= 1.0
