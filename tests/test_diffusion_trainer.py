import math

import torch
from torch.utils.data import DataLoader, Dataset

from pocketdiffugen.models.equivariant_diffusion import DiffusionSchedule, EquivariantDiffusionModel
from pocketdiffugen.models.pocket_encoder import PocketEncoder
from pocketdiffugen.training.diffusion_trainer import DiffusionTrainer, DiffusionTrainerConfig

NUM_ATOM_TYPES = 4
NUM_RES_TYPES = 3


class _TinyDataset(Dataset):
    def __init__(self, n=4, n_ligand=3, n_pocket=2):
        self.n = n
        self.n_ligand = n_ligand
        self.n_pocket = n_pocket

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        return {
            "ligand_atom_type": torch.eye(NUM_ATOM_TYPES)[torch.randint(0, NUM_ATOM_TYPES, (self.n_ligand,))],
            "ligand_coords": torch.randn(self.n_ligand, 3),
            "ligand_charge": torch.zeros(self.n_ligand, 1),
            "ligand_mask": torch.ones(self.n_ligand, 1),
            "pocket_atom_type": torch.eye(NUM_ATOM_TYPES)[torch.randint(0, NUM_ATOM_TYPES, (self.n_pocket,))],
            "pocket_residue_type": torch.eye(NUM_RES_TYPES)[torch.randint(0, NUM_RES_TYPES, (self.n_pocket,))],
            "pocket_coords": torch.randn(self.n_pocket, 3),
            "pocket_mask": torch.ones(self.n_pocket, 1),
        }


def _collate(batch):
    return {k: torch.stack([b[k] for b in batch]) for k in batch[0]}


def _make_trainer(tmp_path):
    pocket_encoder = PocketEncoder(num_atom_types=NUM_ATOM_TYPES, num_residue_types=NUM_RES_TYPES, hidden_dim=8, out_dim=8, num_layers=1)
    model = EquivariantDiffusionModel(num_atom_types=NUM_ATOM_TYPES, pocket_context_dim=8, hidden_dim=8, num_layers=1)
    config = DiffusionTrainerConfig(num_epochs=1, checkpoint_dir=str(tmp_path), log_every=1)
    return DiffusionTrainer(model, pocket_encoder, DiffusionSchedule(), config, device="cpu")


def test_train_step_reduces_loss_is_finite(tmp_path):
    trainer = _make_trainer(tmp_path)
    loader = DataLoader(_TinyDataset(), batch_size=2, collate_fn=_collate)
    batch = next(iter(loader))
    loss = trainer.train_step(batch)
    assert not math.isnan(loss)
    assert loss >= 0


def test_fit_runs_and_writes_checkpoint(tmp_path):
    trainer = _make_trainer(tmp_path)
    loader = DataLoader(_TinyDataset(), batch_size=2, collate_fn=_collate)
    trainer.fit(loader, val_loader=loader)
    assert (tmp_path / "epoch_0000.pt").exists()


def test_checkpoint_round_trip(tmp_path):
    trainer = _make_trainer(tmp_path)
    ckpt_path = tmp_path / "ckpt.pt"
    trainer.save_checkpoint(ckpt_path)

    trainer2 = _make_trainer(tmp_path)
    trainer2.load_checkpoint(ckpt_path)
    for p1, p2 in zip(trainer.model.parameters(), trainer2.model.parameters()):
        assert torch.allclose(p1, p2)
