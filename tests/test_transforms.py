import numpy as np

from pocketdiffugen.data.transforms import add_coordinate_noise, random_rigid_augmentation


def test_random_rigid_augmentation_preserves_relative_geometry():
    rng = np.random.default_rng(0)
    pocket = rng.normal(size=(10, 3)).astype(np.float32)
    ligand = rng.normal(size=(5, 3)).astype(np.float32)

    pocket_aug, ligand_aug = random_rigid_augmentation(pocket, ligand, seed=0)

    def pairwise_dists(coords):
        diff = coords[:, None, :] - coords[None, :, :]
        return np.linalg.norm(diff, axis=-1)

    combined = np.concatenate([pocket, ligand], axis=0)
    combined_aug = np.concatenate([pocket_aug, ligand_aug], axis=0)
    assert np.allclose(pairwise_dists(combined), pairwise_dists(combined_aug), atol=1e-3)


def test_add_coordinate_noise_changes_but_bounds_displacement():
    rng = np.random.default_rng(1)
    coords = rng.normal(size=(8, 3)).astype(np.float32)
    noisy = add_coordinate_noise(coords, sigma=0.05, seed=1)
    assert not np.allclose(coords, noisy)
    assert np.abs(noisy - coords).max() < 1.0  # small sigma -> small displacement
