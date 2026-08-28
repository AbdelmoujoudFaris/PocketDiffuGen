from typer.testing import CliRunner

from pocketdiffugen.cli import app

runner = CliRunner()


def test_generate_fails_clearly_without_checkpoint(tmp_path):
    pdb_path = tmp_path / "target.pdb"
    pdb_path.write_text("END\n")
    result = runner.invoke(
        app,
        ["generate", "--pdb", str(pdb_path), "--checkpoint", str(tmp_path / "missing.pt")],
    )
    assert result.exit_code != 0
    assert "Checkpoint not found" in str(result.output) + str(result.exception)


def test_analyze_runs_on_small_sdf(tmp_path):
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    sdf_path = tmp_path / "mols.sdf"
    writer = Chem.SDWriter(str(sdf_path))
    writer.write(mol)
    writer.close()

    out_dir = tmp_path / "out"
    result = runner.invoke(app, ["analyze", "--sdf", str(sdf_path), "--out-dir", str(out_dir)])
    assert result.exit_code == 0, result.output
    assert (out_dir / "properties.csv").exists()
