import torch
from typer.testing import CliRunner

from pocketdiffugen.cli import app
from pocketdiffugen.data.featurization import ATOM_TYPES, RESIDUE_TYPES
from pocketdiffugen.models.equivariant_diffusion import EquivariantDiffusionModel
from pocketdiffugen.models.pocket_encoder import PocketEncoder

runner = CliRunner()

_TINY_PDB = """\
ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C
ATOM      2  CA  GLY A   2       3.800   0.000   0.000  1.00  0.00           C
ATOM      3  CA  SER A   3       4.500   1.200   0.500  1.00  0.00           C
HETATM    4  C1  LIG A 101       1.000   1.000   1.000  1.00  0.00           C
END
"""


def test_generate_end_to_end_with_freshly_initialized_checkpoint(tmp_path):
    # Build a checkpoint matching the CLI's default (untrained) architecture --
    # this exercises the full generate -> decode -> write-SDF path without
    # needing any real pre-trained weights.
    pocket_encoder = PocketEncoder(num_atom_types=len(ATOM_TYPES), num_residue_types=len(RESIDUE_TYPES))
    model = EquivariantDiffusionModel(
        num_atom_types=len(ATOM_TYPES), pocket_context_dim=pocket_encoder.egnn.embed_out.out_features
    )
    ckpt_path = tmp_path / "ckpt.pt"
    torch.save({"model": model.state_dict(), "pocket_encoder": pocket_encoder.state_dict()}, ckpt_path)

    pdb_path = tmp_path / "target.pdb"
    pdb_path.write_text(_TINY_PDB)
    out_sdf = tmp_path / "generated.sdf"

    result = runner.invoke(
        app,
        [
            "generate",
            "--pdb", str(pdb_path),
            "--checkpoint", str(ckpt_path),
            "--ligand-resname", "LIG",
            "--num-molecules", "1",
            "--num-ligand-atoms", "4",
            "--num-diffusion-steps", "2",
            "--out-sdf", str(out_sdf),
            "--device", "cpu",
        ],
    )
    assert result.exit_code == 0, result.output
    assert out_sdf.exists()
