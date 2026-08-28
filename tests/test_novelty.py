from rdkit import Chem

from pocketdiffugen.analysis.novelty import murcko_scaffold, scaffold_novelty


def test_murcko_scaffold_of_toluene_is_benzene():
    mol = Chem.MolFromSmiles("Cc1ccccc1")
    scaffold = murcko_scaffold(mol)
    assert scaffold == Chem.MolToSmiles(Chem.MolFromSmiles("c1ccccc1"))


def test_murcko_scaffold_none_for_invalid_mol():
    assert murcko_scaffold(None) is None


def test_scaffold_novelty_detects_known_scaffold():
    reference = [Chem.MolFromSmiles("c1ccccc1CC")]  # ethylbenzene, same benzene scaffold
    generated = [Chem.MolFromSmiles("Cc1ccccc1"), Chem.MolFromSmiles("c1ccncc1")]  # toluene (known scaffold), pyridine (novel)
    result = scaffold_novelty(generated, reference)
    assert result["scaffold_novelty_fraction"] == 0.5
