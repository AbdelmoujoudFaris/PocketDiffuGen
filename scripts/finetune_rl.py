"""Hydra entry point for REINFORCE/PPO fine-tuning of a pre-trained diffusion
model against the composite multi-objective reward, on a single fixed target
pocket (the common "target-specific optimization" use case).

    python scripts/finetune_rl.py training=rl_finetune \\
        +target_pdb=data/targets/AKT1.pdb +target_ligand_resname=STU
"""
from __future__ import annotations

import hydra
import torch
from omegaconf import DictConfig

from pocketdiffugen.data.featurization import ATOM_TYPES, RESIDUE_TYPES, featurize_pocket, pad_batch
from pocketdiffugen.generation.batch_generate import decode_to_mols
from pocketdiffugen.generation.sampler import DiffusionSampler
from pocketdiffugen.models.equivariant_diffusion import DiffusionSchedule, EquivariantDiffusionModel
from pocketdiffugen.models.pocket_encoder import PocketEncoder
from pocketdiffugen.synthesis.sa_score import SAScorer
from pocketdiffugen.training.reward import CompositeReward, RewardWeights
from pocketdiffugen.training.rl_finetune import ReinforceFineTuner, RLFineTuneConfig
from pocketdiffugen.utils.chem import load_pocket_from_pdb
from pocketdiffugen.utils.logging import setup_logging


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    setup_logging()
    device = cfg.device if torch.cuda.is_available() else "cpu"

    num_atom_types = len(ATOM_TYPES)
    pocket_encoder = PocketEncoder(
        num_atom_types=num_atom_types, num_residue_types=len(RESIDUE_TYPES),
        hidden_dim=cfg.model.pocket_encoder.hidden_dim, out_dim=cfg.model.pocket_encoder.out_dim,
        num_layers=cfg.model.pocket_encoder.num_layers, knn_k=cfg.model.pocket_encoder.knn_k,
    ).to(device)
    model = EquivariantDiffusionModel(
        num_atom_types=num_atom_types, pocket_context_dim=cfg.model.pocket_encoder.out_dim,
        hidden_dim=cfg.model.diffusion.hidden_dim, num_layers=cfg.model.diffusion.num_layers,
    ).to(device)

    ckpt = torch.load(cfg.training.pretrained_checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    pocket_encoder.load_state_dict(ckpt["pocket_encoder"])

    residues = load_pocket_from_pdb(cfg.target_pdb, ligand_resname=cfg.get("target_ligand_resname"))
    pocket_feats = featurize_pocket(residues)
    p_atom_type, p_mask = pad_batch([pocket_feats["atom_type"]])
    p_residue_type, _ = pad_batch([pocket_feats["residue_type"]])
    p_coords, _ = pad_batch([pocket_feats["coords"]])
    p_atom_type = torch.from_numpy(p_atom_type).to(device)
    p_residue_type = torch.from_numpy(p_residue_type).to(device)
    p_coords = torch.from_numpy(p_coords).to(device)
    p_mask = torch.from_numpy(p_mask).to(device)

    with torch.no_grad():
        pocket_h, pocket_x = pocket_encoder(p_atom_type, p_residue_type, p_coords, p_mask)

    sampler = DiffusionSampler(model, DiffusionSchedule(s=cfg.model.schedule.s), num_steps=cfg.model.sampling.num_steps)
    reward_weights = RewardWeights(**{k: v for k, v in cfg.training.reward_weights.items()})
    reward_fn = CompositeReward(weights=reward_weights, sa_scorer=SAScorer())

    rl_kwargs = {
        k: v for k, v in cfg.training.items()
        if k not in ("name", "reward_weights", "pretrained_checkpoint")
    }
    finetuner = ReinforceFineTuner(sampler, reward_fn, decode_to_mols, RLFineTuneConfig(**rl_kwargs), device=device)

    batch_size = cfg.training.batch_size

    def pocket_batches():
        while True:
            yield (
                pocket_h.expand(batch_size, -1, -1),
                pocket_x.expand(batch_size, -1, -1),
                p_mask.expand(batch_size, -1, -1),
                cfg.target_pdb,
            )

    finetuner.fit(pocket_batches())


if __name__ == "__main__":
    main()
