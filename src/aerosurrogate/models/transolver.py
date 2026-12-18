"""Transolver-style transformer for point clouds / unstructured meshes.

Idea (Wu et al., "Transolver", ICML 2024): plain attention over 200k mesh nodes is
impossible (N^2), so each node is softly assigned to M learned "physical states"
(slices). Slices are pooled into M tokens, attention runs among the M tokens only,
and the result is scattered back to every node with the same soft weights.
Cost is O(N * M) instead of O(N^2).

Shapes: B = batch (1 for AirfRANS), N = nodes, C = channels, H = heads, M = slices, D = head dim.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PhysicsAttention(nn.Module):
    def __init__(self, dim: int, heads: int = 8, slices: int = 32, dropout: float = 0.0):
        super().__init__()
        assert dim % heads == 0
        self.h, self.d = heads, dim // heads
        self.in_fx = nn.Linear(dim, dim)  # features that get pooled
        self.in_x = nn.Linear(dim, dim)  # features that decide slice membership
        self.to_slice = nn.Linear(self.d, slices)
        self.temperature = nn.Parameter(torch.full((1, heads, 1, 1), 0.5))
        self.qkv = nn.Linear(self.d, 3 * self.d, bias=False)
        self.out = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(dropout))
        self.dropout = dropout

    def forward(self, x):  # x: (B, N, C)
        B, N, _ = x.shape
        fx = self.in_fx(x).view(B, N, self.h, self.d).transpose(1, 2)  # B H N D
        xm = self.in_x(x).view(B, N, self.h, self.d).transpose(1, 2)  # B H N D
        w = F.softmax(self.to_slice(xm) / self.temperature.clamp(min=0.05), dim=-1)  # B H N M
        norm = w.sum(2).unsqueeze(-1) + 1e-5  # B H M 1
        tokens = torch.einsum("bhnm,bhnd->bhmd", w, fx) / norm  # B H M D
        q, k, v = self.qkv(tokens).chunk(3, dim=-1)
        tokens = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        out = torch.einsum("bhmd,bhnm->bhnd", tokens, w)  # scatter back to nodes
        out = out.transpose(1, 2).reshape(B, N, self.h * self.d)
        return self.out(out)


class Block(nn.Module):
    def __init__(self, dim, heads, slices, mlp_ratio=2, dropout=0.0):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = PhysicsAttention(dim, heads, slices, dropout)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Linear(dim * mlp_ratio, dim))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class Transolver(nn.Module):
    def __init__(self, in_dim=7, out_dim=4, dim=256, depth=8, heads=8, slices=32, mlp_ratio=2,
                 dropout=0.0, **_):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(in_dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))
        self.blocks = nn.ModuleList(Block(dim, heads, slices, mlp_ratio, dropout) for _ in range(depth))
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, out_dim))

    def forward(self, batch):
        x = batch["x"]
        squeeze = x.dim() == 2
        if squeeze:
            x = x.unsqueeze(0)
        h = self.embed(x)
        for blk in self.blocks:
            h = blk(h)
        y = self.head(h)
        return y.squeeze(0) if squeeze else y
