import torch

from pocketdiffugen.generation.batch_generate import decode_to_mols
from pocketdiffugen.generation.sampler import DiffusionSampler
from pocketdiffugen.models.equivariant_diffusion import DiffusionSchedule, EquivariantDiffusionModel

NUM_ATOM_TYPES = 5
POCKET_DIM = 8


def _tiny_setup(batch=2, n_ligand=4, n_pocket=3):
    torch.manual_seed(0)
    model = EquivariantDiffusionModel(
        num_atom_types=NUM_ATOM_TYPES, pocket_context_dim=POCKET_DIM, hidden_dim=16, num_layers=2
    )
    schedule = DiffusionSchedule()
    pocket_h = torch.randn(batch, n_pocket, POCKET_DIM)
    pocket_x = torch.randn(batch, n_pocket, 3)
    pocket_mask = torch.ones(batch, n_pocket, 1)
    return model, schedule, pocket_h, pocket_x, pocket_mask


def test_loss_is_finite_and_scalar():
    model, schedule, pocket_h, pocket_x, pocket_mask = _tiny_setup()
    ligand_mask = torch.ones(2, 4, 1)
    h0 = torch.eye(NUM_ATOM_TYPES)[torch.randint(0, NUM_ATOM_TYPES, (2, 4))]
    x0 = torch.randn(2, 4, 3)
    c0 = torch.zeros(2, 4, 1)
    loss = model.loss(schedule, h0, x0, c0, ligand_mask, pocket_h, pocket_x, pocket_mask)
    assert loss.dim() == 0
    assert torch.isfinite(loss)


def test_sampler_output_shapes():
    model, schedule, pocket_h, pocket_x, pocket_mask = _tiny_setup()
    sampler = DiffusionSampler(model, schedule, num_steps=5, guidance_scale=0.5)
    traj = sampler.sample(
        num_ligand_atoms=4, pocket_h=pocket_h, pocket_x=pocket_x, pocket_mask=pocket_mask,
        num_atom_types=NUM_ATOM_TYPES,
    )
    assert traj.final_h.shape == (2, 4, NUM_ATOM_TYPES)
    assert traj.final_x.shape == (2, 4, 3)


def test_decode_to_mols_returns_list_of_expected_length():
    model, schedule, pocket_h, pocket_x, pocket_mask = _tiny_setup()
    sampler = DiffusionSampler(model, schedule, num_steps=3)
    traj = sampler.sample(4, pocket_h, pocket_x, pocket_mask, NUM_ATOM_TYPES)
    ligand_mask = torch.ones(2, 4, 1)
    mols = decode_to_mols(traj.final_h, traj.final_x, ligand_mask)
    assert len(mols) == 2  # every sample decodes to a Mol or None, never dropped


def test_score_trajectory_matches_recorded_logprob_immediately_after_rollout():
    model, schedule, pocket_h, pocket_x, pocket_mask = _tiny_setup()
    model.eval()
    sampler = DiffusionSampler(model, schedule, num_steps=4, guidance_scale=0.0)
    traj = sampler.sample(
        4, pocket_h, pocket_x, pocket_mask, NUM_ATOM_TYPES,
        record_logprob=True, record_states=True,
    )
    old_log_prob = traj.total_log_prob()
    new_log_prob = sampler.score_trajectory(traj, pocket_h, pocket_x, pocket_mask)
    # same model, same frozen states -> re-scoring must reproduce the same log-probs
    assert torch.allclose(old_log_prob, new_log_prob, atol=1e-3)
