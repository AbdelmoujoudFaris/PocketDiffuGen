import torch

from pocketdiffugen.models.egnn import EGNN, fully_connected_edge_mask, knn_edge_mask


def _random_batch(B=2, N=6, d=5):
    h = torch.randn(B, N, d)
    x = torch.randn(B, N, 3)
    node_mask = torch.ones(B, N, 1)
    node_mask[:, -1] = 0  # one padding atom per graph
    return h, x, node_mask


def test_egnn_output_shapes():
    h, x, node_mask = _random_batch()
    edge_mask = fully_connected_edge_mask(node_mask)
    model = EGNN(in_node_dim=5, hidden_dim=16, out_node_dim=7, num_layers=2)
    h_out, x_out = model(h, x, node_mask, edge_mask)
    assert h_out.shape == (2, 6, 7)
    assert x_out.shape == (2, 6, 3)


def test_padding_atoms_stay_at_origin():
    h, x, node_mask = _random_batch()
    x = x * node_mask  # padding atom starts at origin, as real pipelines do
    edge_mask = fully_connected_edge_mask(node_mask)
    model = EGNN(in_node_dim=5, hidden_dim=16, out_node_dim=7, num_layers=2)
    _, x_out = model(h, x, node_mask, edge_mask)
    assert torch.allclose(x_out[:, -1], torch.zeros(2, 3), atol=1e-5)


def test_equivariance_under_rotation_and_translation():
    torch.manual_seed(0)
    h, x, node_mask = _random_batch(B=1, N=5)
    edge_mask = fully_connected_edge_mask(node_mask)
    model = EGNN(in_node_dim=5, hidden_dim=16, out_node_dim=5, num_layers=3)
    model.eval()

    h_out1, x_out1 = model(h, x, node_mask, edge_mask)

    # random rotation (orthogonal matrix via QR) + translation
    a = torch.randn(3, 3)
    q, _ = torch.linalg.qr(a)
    t = torch.randn(3)

    x_transformed = x @ q.T + t
    h_out2, x_out2 = model(h, x_transformed, node_mask, edge_mask)

    real = node_mask.squeeze(-1).bool()[0]  # padded atoms are pinned to the
    # origin by the mask (by design -- they carry no physical meaning), so
    # equivariance is only expected, and only meaningful, for real atoms.

    # scalar features h are invariant to the input transform
    assert torch.allclose(h_out1[:, real], h_out2[:, real], atol=1e-4)
    # coordinates transform the same way as the input (equivariance)
    expected = x_out1 @ q.T + t
    assert torch.allclose(x_out2[:, real], expected[:, real], atol=1e-3)


def test_knn_edge_mask_respects_k_and_padding():
    _, x, node_mask = _random_batch(B=1, N=6)
    edge_mask = knn_edge_mask(x, node_mask, k=2)
    assert edge_mask.shape == (1, 6, 6, 1)
    # padded node has no outgoing edges
    assert edge_mask[0, -1].sum() == 0
    # each real node has at most k=2 outgoing edges
    real_out_degree = edge_mask[0, :-1].sum(dim=1)
    assert (real_out_degree <= 2).all()
