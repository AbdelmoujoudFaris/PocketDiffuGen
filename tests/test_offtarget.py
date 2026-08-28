import json

from pocketdiffugen.analysis.offtarget import OffTargetPanel


def test_panel_flags_similar_molecule():
    panel = OffTargetPanel({"hERG": ["CCOc1ccc(CCNC(C)Cc2ccc(OC)c(OC)c2)cc1"]}, similarity_threshold=0.9)
    sims = panel.screen(__import__("rdkit").Chem.MolFromSmiles("CCOc1ccc(CCNC(C)Cc2ccc(OC)c(OC)c2)cc1"))
    assert sims["hERG"] == 1.0  # identical molecule -> perfect similarity
    assert "hERG" in panel.flag_hits(__import__("rdkit").Chem.MolFromSmiles("CCOc1ccc(CCNC(C)Cc2ccc(OC)c(OC)c2)cc1"))


def test_panel_does_not_flag_dissimilar_molecule():
    panel = OffTargetPanel({"hERG": ["CCOc1ccc(CCNC(C)Cc2ccc(OC)c(OC)c2)cc1"]}, similarity_threshold=0.9)
    from rdkit import Chem

    hits = panel.flag_hits(Chem.MolFromSmiles("CCO"))
    assert hits == []


def test_panel_from_json(tmp_path):
    data = {"COX1": ["CC(=O)Oc1ccccc1C(=O)O"]}
    path = tmp_path / "panel.json"
    path.write_text(json.dumps(data))
    panel = OffTargetPanel.from_json(path)
    assert "COX1" in panel._fps


def test_batch_flag_and_none_molecule():
    panel = OffTargetPanel({"hERG": ["CCOc1ccc(CCNC(C)Cc2ccc(OC)c(OC)c2)cc1"]})
    results = panel.batch_flag([None])
    assert results == [[]]
