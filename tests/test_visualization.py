import numpy as np

from pocketdiffugen.analysis.visualization import (
    mol_to_svg_base64,
    morgan_fingerprint_matrix,
    pose_viewer_html,
    property_histogram_png_base64,
)


def test_mol_to_svg_base64_produces_data_uri(ethanol_mol):
    uri = mol_to_svg_base64(ethanol_mol)
    assert uri.startswith("data:image/svg+xml;base64,")


def test_morgan_fingerprint_matrix_shape(ethanol_mol, aspirin_mol):
    mat = morgan_fingerprint_matrix([ethanol_mol, aspirin_mol, None], n_bits=256)
    assert mat.shape == (3, 256)
    assert np.allclose(mat[2], 0.0)  # None molecule -> all-zero row


def test_property_histogram_png_base64():
    values = np.random.default_rng(0).normal(size=100)
    uri = property_histogram_png_base64(values, "Test", "x")
    assert uri.startswith("data:image/png;base64,")


def test_pose_viewer_html_embeds_files(tmp_path):
    protein_path = tmp_path / "protein.pdb"
    ligand_path = tmp_path / "ligand.pdb"
    protein_path.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000\nEND\n")
    ligand_path.write_text("ATOM      1  C1  LIG A   1       1.000   1.000   1.000\nEND\n")

    html = pose_viewer_html(str(protein_path), str(ligand_path))
    assert "ngl-viewport" in html
    assert "NGL.Stage" in html
