"""Baselines: per-node MLP, PointNet (global shape context), and a kNN GraphSAGE.

GraphSAGE here builds a k-nearest-neighbour graph on node positions in pure PyTorch,
so it runs without PyTorch Geometric. Week 2 task: swap in `torch_geometric.nn.SAGEConv`
on the real mesh edges and compare.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def mlp(sizes, act=nn.GELU, last_act=False):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2 or last_act:
            layers.append(act())
    return nn.Sequential(*layers)


class NodeMLP(nn.Module):
    """Every node predicted independently. If fancy models can't beat this, something is wrong."""

    pointwise = True  # predictions do not depend on which other points are in the batch

    def __init__(self, in_dim=7, out_dim=4, dim=256, depth=5, **_):
        super().__init__()
        self.net = mlp([in_dim] + [dim] * depth + [out_dim])

    def forward(self, batch):
        return self.net(batch["x"])


class PointNet(nn.Module):
    """Per-node features + a max-pooled global feature describing the whole airfoil."""

    def __init__(self, in_dim=7, out_dim=4, dim=256, **_):
        super().__init__()
        self.local = mlp([in_dim, dim // 2, dim], last_act=True)
        self.glob = mlp([dim, dim, dim * 2], last_act=True)
        self.head = mlp([dim + dim * 2, dim, dim // 2, out_dim])

    def forward(self, batch):
        h = self.local(batch["x"])  # N, dim
        g = self.glob(h).max(dim=0, keepdim=True).values  # 1, 2dim
        return self.head(torch.cat([h, g.expand(h.shape[0], -1)], dim=-1))


@torch.no_grad()
def knn_graph(pos: torch.Tensor, k: int, chunk: int = 4096) -> torch.Tensor:
    """Returns (N, k) neighbour indices (excluding self). Chunked to fit in GPU memory."""
    out = []
    for s in range(0, pos.shape[0], chunk):
        d = torch.cdist(pos[s:s + chunk], pos)
        out.append(d.topk(k + 1, largest=False).indices[:, 1:])
    return torch.cat(out)


class SAGELayer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.lin_self, self.lin_nb = nn.Linear(dim, dim), nn.Linear(dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, h, nbr):
        agg = h[nbr].mean(dim=1)  # mean over neighbours
        return h + torch.nn.functional.gelu(self.norm(self.lin_self(h) + self.lin_nb(agg)))


class KNNGraphSAGE(nn.Module):
    def __init__(self, in_dim=7, out_dim=4, dim=128, depth=6, k=8, **_):
        super().__init__()
        self.k = k
        self.enc = mlp([in_dim, dim, dim])
        self.layers = nn.ModuleList(SAGELayer(dim) for _ in range(depth))
        self.dec = mlp([dim, dim, out_dim])

    def forward(self, batch):
        nbr = knn_graph(batch["pos"], self.k)
        h = self.enc(batch["x"])
        for layer in self.layers:
            h = layer(h, nbr)
        return self.dec(h)
