"""Hydra entry point for pre-training the pocket-conditioned diffusion model.

    python scripts/train_diffusion.py data=crossdocked2020 training.num_epochs=200
"""
from __future__ import annotations

import hydra
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from pocketdiffugen.data.datasets import PocketLigandDataset, collate_pocket_ligand
from pocketdiffugen.data.featurization import ATOM_TYPES, RESIDUE_TYPES
from pocketdiffugen.models.equivariant_diffusion import DiffusionSchedule, EquivariantDiffusionModel
from pocketdiffugen.models.pocket_encoder import PocketEncoder
from pocketdiffugen.training.diffusion_trainer import DiffusionTrainer, DiffusionTrainerConfig
from pocketdiffugen.utils.logging import setup_logging


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    setup_logging()

    train_ds = PocketLigandDataset(cfg.data.processed_dir, split="train")
    val_ds = PocketLigandDataset(cfg.data.processed_dir, split="val")
    train_loader = DataLoader(
        train_ds, batch_size=cfg.data.batch_size, shuffle=True,
        num_workers=cfg.data.num_workers, collate_fn=collate_pocket_ligand,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.data.batch_size, shuffle=False,
        num_workers=cfg.data.num_workers, collate_fn=collate_pocket_ligand,
    )

    pocket_encoder = PocketEncoder(
        num_atom_types=len(ATOM_TYPES),
        num_residue_types=len(RESIDUE_TYPES),
        esm_dim=cfg.model.pocket_encoder.esm_dim,
        hidden_dim=cfg.model.pocket_encoder.hidden_dim,
        out_dim=cfg.model.pocket_encoder.out_dim,
        num_layers=cfg.model.pocket_encoder.num_layers,
        knn_k=cfg.model.pocket_encoder.knn_k,
    )
    model = EquivariantDiffusionModel(
        num_atom_types=len(ATOM_TYPES),
        pocket_context_dim=cfg.model.pocket_encoder.out_dim,
        hidden_dim=cfg.model.diffusion.hidden_dim,
        num_layers=cfg.model.diffusion.num_layers,
        cond_dropout=cfg.model.diffusion.cond_dropout,
    )
    schedule = DiffusionSchedule(s=cfg.model.schedule.s)

    training_kwargs = {k: v for k, v in cfg.training.items() if k != "name"}
    trainer_cfg = DiffusionTrainerConfig(**training_kwargs)
    trainer = DiffusionTrainer(model, pocket_encoder, schedule, trainer_cfg, device=cfg.device)
    trainer.fit(train_loader, val_loader)


if __name__ == "__main__":
    main()
