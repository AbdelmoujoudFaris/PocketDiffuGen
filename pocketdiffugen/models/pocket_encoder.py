"""Pocket encoder: turns a protein binding-pocket graph into per-atom context
embeddings that condition the ligand diffusion model.

Node features combine:
  - atom-type one-hot (element)
  - residue-type one-hot (amino acid)
  - optional ESM-2 per-residue sequence embedding (see `esm_embedding.py` hook)

The encoder itself is a plain (non-generative) EGNN stack: it consumes the
pocket's 3D coordinates once, equivariantly, and outputs invariant scalar
embeddings h_pocket (rotation/translation invariant by construction, since only
the final scalar features are read out) plus the original coordinates, which are
kept for cross-graph distance conditioning in the diffusion denoiser.
"""
from __future__ import annotations

import torch
from torch import nn

from pocketdiffugen.models.egnn import EGNN, knn_edge_mask


class PocketEncoder(nn.Module):
    def __init__(
        self,
        num_atom_types: int,
        num_residue_types: int,
        esm_dim: int = 0,
        hidden_dim: int = 128,
        out_dim: int = 128,
        num_layers: int = 4,
        knn_k: int = 16,
    ) -> None:
        super().__init__()
        self.knn_k = knn_k
        in_dim = num_atom_types + num_residue_types + esm_dim
        self.egnn = EGNN(
            in_node_dim=in_dim,
            hidden_dim=hidden_dim,
            out_node_dim=out_dim,
            num_layers=num_layers,
        )

    def forward(
        self,
        atom_type: torch.Tensor,       # (B, Np, num_atom_types) one-hot
        residue_type: torch.Tensor,    # (B, Np, num_residue_types) one-hot
        coords: torch.Tensor,          # (B, Np, 3)
        node_mask: torch.Tensor,       # (B, Np, 1)
        esm_embedding: torch.Tensor | None = None,  # (B, Np, esm_dim)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        feats = [atom_type, residue_type]
        if esm_embedding is not None:
            feats.append(esm_embedding)
        h = torch.cat(feats, dim=-1)

        edge_mask = knn_edge_mask(coords, node_mask, k=self.knn_k)
        h_out, x_out = self.egnn(h, coords.clone(), node_mask, edge_mask)
        return h_out, x_out
