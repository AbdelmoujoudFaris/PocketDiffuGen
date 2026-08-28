"""E(n)-Equivariant Graph Neural Network layers (Satorras et al., 2021 / EDM-style).

Operates on batched, padded graphs:
    h: (B, N, d_h)   node scalar features
    x: (B, N, 3)     node coordinates
    node_mask: (B, N, 1)      1 for real atoms, 0 for padding
    edge_mask: (B, N, N, 1)   1 for edges to attend over (e.g. k-NN or fully connected minus self)

Coordinate updates are equivariant to rotations/translations/reflections of `x`;
scalar features (atom type logits, hidden state) are invariant, since they are only
ever combined with rotation-invariant quantities (pairwise distances).
"""
from __future__ import annotations

import torch
from torch import nn


def _mlp(dims: list[int], act: type[nn.Module] = nn.SiLU, final_act: bool = False) -> nn.Sequential:
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2 or final_act:
            layers.append(act())
    return nn.Sequential(*layers)


class EGNNLayer(nn.Module):
    """A single equivariant message-passing layer.

    Message on edge (i, j):  m_ij = phi_e(h_i, h_j, ||x_i - x_j||^2, a_ij)
    Coordinate update:       x_i <- x_i + sum_j (x_i - x_j) * phi_x(m_ij)   [equivariant]
    Node update:             h_i <- h_i + phi_h(h_i, sum_j m_ij)           [invariant]

    `a_ij` is an optional edge attribute (e.g. bond type, one-hot distance bin).
    """

    def __init__(
        self,
        hidden_dim: int,
        edge_attr_dim: int = 0,
        coord_clamp: float = 10.0,
        update_coords: bool = True,
        attention: bool = True,
    ) -> None:
        super().__init__()
        self.update_coords = update_coords
        self.attention = attention
        self.coord_clamp = coord_clamp

        edge_in = hidden_dim * 2 + 1 + edge_attr_dim  # h_i, h_j, dist^2, edge_attr
        self.edge_mlp = _mlp([edge_in, hidden_dim, hidden_dim], final_act=True)

        if attention:
            self.att_mlp = nn.Sequential(nn.Linear(hidden_dim, 1), nn.Sigmoid())

        self.node_mlp = _mlp([hidden_dim * 2, hidden_dim, hidden_dim])

        if update_coords:
            self.coord_mlp = _mlp([hidden_dim, hidden_dim, 1])
            nn.init.xavier_uniform_(self.coord_mlp[-1].weight, gain=0.001)

    def forward(
        self,
        h: torch.Tensor,
        x: torch.Tensor,
        node_mask: torch.Tensor,
        edge_mask: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, N, _ = h.shape

        h_i = h.unsqueeze(2).expand(B, N, N, -1)
        h_j = h.unsqueeze(1).expand(B, N, N, -1)

        rel_pos = x.unsqueeze(2) - x.unsqueeze(1)  # (B, N, N, 3), equivariant vector
        dist2 = (rel_pos ** 2).sum(dim=-1, keepdim=True)  # (B, N, N, 1), invariant

        edge_in = [h_i, h_j, dist2]
        if edge_attr is not None:
            edge_in.append(edge_attr)
        m_ij = self.edge_mlp(torch.cat(edge_in, dim=-1))  # (B, N, N, hidden)

        if self.attention:
            m_ij = m_ij * self.att_mlp(m_ij)

        m_ij = m_ij * edge_mask  # zero out non-edges / padding

        if self.update_coords:
            coord_weight = self.coord_mlp(m_ij)  # (B, N, N, 1), invariant scalar
            coord_weight = coord_weight.clamp(-self.coord_clamp, self.coord_clamp)
            x_update = (rel_pos * coord_weight * edge_mask).sum(dim=2)
            # normalize by degree to keep scale stable
            degree = edge_mask.sum(dim=2).clamp(min=1.0)
            x = x + x_update / degree
            x = x * node_mask  # keep padding atoms at origin

        m_i = m_ij.sum(dim=2)  # aggregate messages, (B, N, hidden)
        h = h + self.node_mlp(torch.cat([h, m_i], dim=-1))
        h = h * node_mask

        return h, x


class EGNN(nn.Module):
    """Stack of EGNN layers with an input/output projection."""

    def __init__(
        self,
        in_node_dim: int,
        hidden_dim: int,
        out_node_dim: int,
        num_layers: int = 6,
        edge_attr_dim: int = 0,
        attention: bool = True,
    ) -> None:
        super().__init__()
        self.embed_in = nn.Linear(in_node_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [
                EGNNLayer(hidden_dim, edge_attr_dim=edge_attr_dim, attention=attention)
                for _ in range(num_layers)
            ]
        )
        self.embed_out = nn.Linear(hidden_dim, out_node_dim)

    def forward(
        self,
        h: torch.Tensor,
        x: torch.Tensor,
        node_mask: torch.Tensor,
        edge_mask: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.embed_in(h) * node_mask
        for layer in self.layers:
            h, x = layer(h, x, node_mask, edge_mask, edge_attr)
        h = self.embed_out(h) * node_mask
        return h, x


def fully_connected_edge_mask(node_mask: torch.Tensor) -> torch.Tensor:
    """Build a fully-connected (minus self-loops) edge mask from a node mask.

    node_mask: (B, N, 1) -> edge_mask: (B, N, N, 1)
    """
    _B, N, _ = node_mask.shape
    pair = node_mask @ node_mask.transpose(1, 2)  # (B, N, N)
    eye = torch.eye(N, device=node_mask.device).unsqueeze(0)
    pair = pair * (1 - eye)
    return pair.unsqueeze(-1)


def knn_edge_mask(x: torch.Tensor, node_mask: torch.Tensor, k: int) -> torch.Tensor:
    """Build a k-nearest-neighbour edge mask in 3D, respecting padding."""
    B, N, _ = node_mask.shape
    dist = torch.cdist(x, x)  # (B, N, N)
    pair_mask = node_mask @ node_mask.transpose(1, 2)
    eye = torch.eye(N, device=x.device).unsqueeze(0)
    dist = dist.masked_fill((1 - pair_mask).bool() | eye.bool(), float("inf"))
    k = min(k, N - 1) if N > 1 else 0
    if k <= 0:
        return torch.zeros(B, N, N, 1, device=x.device)
    _, idx = torch.topk(dist, k=k, dim=-1, largest=False)
    edge_mask = torch.zeros(B, N, N, device=x.device)
    edge_mask.scatter_(-1, idx, 1.0)
    edge_mask = edge_mask * pair_mask
    return edge_mask.unsqueeze(-1)
