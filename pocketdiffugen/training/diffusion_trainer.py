"""Pre-training loop for the pocket-conditioned equivariant diffusion model."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from pocketdiffugen.models.equivariant_diffusion import DiffusionSchedule, EquivariantDiffusionModel
from pocketdiffugen.models.pocket_encoder import PocketEncoder

logger = logging.getLogger(__name__)


@dataclass
class DiffusionTrainerConfig:
    lr: float = 2e-4
    weight_decay: float = 1e-12
    num_epochs: int = 100
    grad_clip: float = 1.0
    checkpoint_dir: str = "checkpoints/diffusion"
    log_every: int = 50
    use_wandb: bool = False
    wandb_project: str = "pocketdiffugen"


class DiffusionTrainer:
    def __init__(
        self,
        model: EquivariantDiffusionModel,
        pocket_encoder: PocketEncoder,
        schedule: DiffusionSchedule,
        config: DiffusionTrainerConfig,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ) -> None:
        self.model = model.to(device)
        self.pocket_encoder = pocket_encoder.to(device)
        self.schedule = schedule
        self.config = config
        self.device = device
        self.optimizer = torch.optim.AdamW(
            list(model.parameters()) + list(pocket_encoder.parameters()),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )
        self._wandb = None
        if config.use_wandb:
            import wandb

            self._wandb = wandb
            wandb.init(project=config.wandb_project, config=vars(config))

    def _to_device(self, batch: dict) -> dict:
        return {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in batch.items()}

    def train_step(self, batch: dict) -> float:
        batch = self._to_device(batch)
        pocket_h, pocket_x = self.pocket_encoder(
            batch["pocket_atom_type"],
            batch["pocket_residue_type"],
            batch["pocket_coords"],
            batch["pocket_mask"],
            batch.get("pocket_esm_embedding"),
        )
        loss = self.model.loss(
            self.schedule,
            h0=batch["ligand_atom_type"],
            x0=batch["ligand_coords"],
            charge0=batch["ligand_charge"],
            ligand_mask=batch["ligand_mask"],
            pocket_h=pocket_h,
            pocket_x=pocket_x,
            pocket_mask=batch["pocket_mask"],
        )
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
        self.optimizer.step()
        return float(loss.item())

    def fit(self, train_loader: DataLoader, val_loader: DataLoader | None = None) -> None:
        Path(self.config.checkpoint_dir).mkdir(parents=True, exist_ok=True)
        step = 0
        for epoch in range(self.config.num_epochs):
            self.model.train()
            for batch in train_loader:
                loss = self.train_step(batch)
                if step % self.config.log_every == 0:
                    logger.info("epoch=%d step=%d loss=%.4f", epoch, step, loss)
                    if self._wandb is not None:
                        self._wandb.log({"train/loss": loss, "epoch": epoch}, step=step)
                step += 1

            if val_loader is not None:
                val_loss = self.evaluate(val_loader)
                logger.info("epoch=%d val_loss=%.4f", epoch, val_loss)
                if self._wandb is not None:
                    self._wandb.log({"val/loss": val_loss, "epoch": epoch}, step=step)

            self.save_checkpoint(Path(self.config.checkpoint_dir) / f"epoch_{epoch:04d}.pt")

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> float:
        self.model.eval()
        total, count = 0.0, 0
        for batch in loader:
            batch = self._to_device(batch)
            pocket_h, pocket_x = self.pocket_encoder(
                batch["pocket_atom_type"],
                batch["pocket_residue_type"],
                batch["pocket_coords"],
                batch["pocket_mask"],
                batch.get("pocket_esm_embedding"),
            )
            loss = self.model.loss(
                self.schedule,
                h0=batch["ligand_atom_type"],
                x0=batch["ligand_coords"],
                charge0=batch["ligand_charge"],
                ligand_mask=batch["ligand_mask"],
                pocket_h=pocket_h,
                pocket_x=pocket_x,
                pocket_mask=batch["pocket_mask"],
            )
            total += float(loss.item())
            count += 1
        return total / max(count, 1)

    def save_checkpoint(self, path: str | Path) -> None:
        torch.save(
            {
                "model": self.model.state_dict(),
                "pocket_encoder": self.pocket_encoder.state_dict(),
                "optimizer": self.optimizer.state_dict(),
            },
            path,
        )

    def load_checkpoint(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model"])
        self.pocket_encoder.load_state_dict(ckpt["pocket_encoder"])
        if "optimizer" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer"])
