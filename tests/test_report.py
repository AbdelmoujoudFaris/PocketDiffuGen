import pandas as pd
from rdkit import Chem

from pocketdiffugen.analysis.report import generate_report


def test_generate_report_writes_html(tmp_path):
    mols = [Chem.MolFromSmiles(s) for s in ["CCO", "CCN", "c1ccccc1"]]
    df = pd.DataFrame({"total_reward": [0.9, 0.5, 0.1], "qed": [0.6, 0.4, 0.2]})

    out_path = tmp_path / "report.html"
    result_path = generate_report(mols, df, out_path, run_name="unit-test", top_k=2)

    assert out_path.exists()
    html = out_path.read_text(encoding="utf-8")
    assert "unit-test" in html
    assert "Top-2 Ranked Candidates" in html
    assert result_path == str(out_path)


def test_generate_report_with_baseline_comparison(tmp_path):
    mols = [Chem.MolFromSmiles("CCO")]
    df = pd.DataFrame({"total_reward": [0.5]})
    out_path = tmp_path / "report.html"
    generate_report(mols, df, out_path, baseline_metrics={"Validity": "70.0%"})
    html = out_path.read_text(encoding="utf-8")
    assert "Comparison vs. Baseline" in html
