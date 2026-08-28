import pytest


@pytest.fixture
def ethanol_mol():
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    AllChem.EmbedMolecule(mol, randomSeed=42)
    return mol


@pytest.fixture
def aspirin_mol():
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles("CC(=O)OC1=CC=CC=C1C(=O)O"))
    AllChem.EmbedMolecule(mol, randomSeed=42)
    return mol


@pytest.fixture
def benzamide_mol():
    from rdkit import Chem

    return Chem.MolFromSmiles("O=C(Nc1ccccc1)c1ccccc1")


@pytest.fixture
def small_smiles_list():
    return ["CCO", "CCN", "c1ccccc1", "CC(=O)O", "CCO"]
