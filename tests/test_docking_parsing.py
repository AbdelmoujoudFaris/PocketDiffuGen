import pytest

from pocketdiffugen.analysis.docking import GninaDocking, VinaDocking, _require_binary


def test_require_binary_raises_with_hint():
    with pytest.raises(FileNotFoundError, match="not found on PATH"):
        _require_binary("definitely_not_a_real_binary_xyz", "Install it from nowhere.")


def test_vina_parses_best_affinity_from_real_output_format():
    stdout = (
        "mode |   affinity | dist from best mode\n"
        "     | (kcal/mol) | rmsd l.b.| rmsd u.b.\n"
        "-----+------------+----------+----------\n"
        "   1       -8.3      0.000      0.000\n"
        "   2       -7.9      1.234      2.345\n"
    )
    assert VinaDocking._parse_best_affinity(stdout) == -8.3


def test_vina_parse_raises_on_unparseable_output():
    with pytest.raises(RuntimeError):
        VinaDocking._parse_best_affinity("no useful output here")


def test_gnina_parses_cnn_affinity_column():
    stdout = "   1        -7.1        6.234       0.812\n"
    assert GninaDocking._parse_best_cnn_affinity(stdout) == 6.234


def test_dock_raises_when_vina_binary_missing(tmp_path):
    docker = VinaDocking()
    with pytest.raises(FileNotFoundError):
        docker.dock(str(tmp_path / "r.pdbqt"), str(tmp_path / "l.pdbqt"), center=(0, 0, 0))
