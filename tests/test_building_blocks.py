import pytest

from pocketdiffugen.synthesis.building_blocks import BuildingBlockCatalog, MolPortAPICatalog


def test_catalog_load_and_contains(tmp_path):
    smiles_file = tmp_path / "blocks.smi"
    smiles_file.write_text("smiles\nCCO\nc1ccccc1\nCC(=O)O\n")

    catalog = BuildingBlockCatalog(smiles_file)
    assert len(catalog) == 3
    assert catalog.contains("CCO")
    assert catalog.contains("OCC")  # same molecule, different SMILES
    assert not catalog.contains("CCCCCCCC")


def test_catalog_contains_false_for_invalid_smiles(tmp_path):
    smiles_file = tmp_path / "blocks.smi"
    smiles_file.write_text("CCO\n")
    catalog = BuildingBlockCatalog(smiles_file)
    assert not catalog.contains("not_a_smiles")


def test_molport_api_requires_key():
    catalog = MolPortAPICatalog()
    with pytest.raises(RuntimeError):
        catalog.contains("CCO")
