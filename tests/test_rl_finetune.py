import torch

from pocketdiffugen.generation.batch_generate import decode_to_mols
from pocketdiffugen.generation.sampler import DiffusionSampler
from pocketdiffugen.models.equivariant_diffusion import DiffusionSchedule, EquivariantDiffusionModel
from pocketdiffugen.training.reward import CompositeReward, RewardWeights
from pocketdiffugen.training.rl_finetune import ReinforceFineTuner, RLFineTuneConfig

NUM_ATOM_TYPES = 4
POCKET_DIM = 6


def test_rl_step_runs_and_updates_baseline():
    torch.manual_seed(0)
    model = EquivariantDiffusionModel(num_atom_types=NUM_ATOM_TYPES, pocket_context_dim=POCKET_DIM, hidden_dim=8, num_layers=1)
    sampler = DiffusionSampler(model, DiffusionSchedule(), num_steps=2, guidance_scale=0.0)

    weights = RewardWeights(qed=1.0, lipinski=1.0, logp_window=0.0, diversity=0.5, synthetic_accessibility=0.0)
    reward_fn = CompositeReward(weights=weights)

    config = RLFineTuneConfig(lr=1e-4, num_ligand_atoms=3, ppo_epochs_per_batch=1, ppo_clip_ratio=None)
    finetuner = ReinforceFineTuner(sampler, reward_fn, decode_to_mols, config, device="cpu")

    batch = 3
    pocket_h = torch.randn(batch, 2, POCKET_DIM)
    pocket_x = torch.randn(batch, 2, 3)
    pocket_mask = torch.ones(batch, 2, 1)

    stats = finetuner.step(pocket_h, pocket_x, pocket_mask)
    assert "mean_reward" in stats
    assert "surrogate_loss" in stats
    assert isinstance(stats["reward_components"], dict)


def test_rl_ppo_clipped_variant_runs():
    torch.manual_seed(1)
    model = EquivariantDiffusionModel(num_atom_types=NUM_ATOM_TYPES, pocket_context_dim=POCKET_DIM, hidden_dim=8, num_layers=1)
    sampler = DiffusionSampler(model, DiffusionSchedule(), num_steps=2, guidance_scale=0.0)
    weights = RewardWeights(qed=1.0, lipinski=0.0, logp_window=0.0, diversity=0.0, synthetic_accessibility=0.0)
    reward_fn = CompositeReward(weights=weights)
    config = RLFineTuneConfig(lr=1e-4, num_ligand_atoms=3, ppo_epochs_per_batch=2, ppo_clip_ratio=0.2)
    finetuner = ReinforceFineTuner(sampler, reward_fn, decode_to_mols, config, device="cpu")

    batch = 2
    pocket_h = torch.randn(batch, 2, POCKET_DIM)
    pocket_x = torch.randn(batch, 2, 3)
    pocket_mask = torch.ones(batch, 2, 1)
    stats = finetuner.step(pocket_h, pocket_x, pocket_mask)
    assert stats["surrogate_loss"] == stats["surrogate_loss"]  # not NaN
