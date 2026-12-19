"""Wrapper that lets any base model resolve the viscous sublayer.

Skin friction depends on the velocity slope in the first ~10 micrometres above the wall. With the
distance input scaled by its standard deviation (about 0.5 m), every node in that layer looks the
same, and errors there hardly count in the loss. This wrapper
  1. adds distance features d / (d + delta) at several scales, from 10 micrometres to 0.1 m;
  2. predicts velocity as out * g(d) with g = d / (d + delta), so it is exactly zero on the wall and
     `out` tends to the wall slope, which is a smooth quantity of order one;
  3. reports per-node weights, so the loss is taken on `out` and the slope counts fully;
  4. with `dynamic`, scales velocity by the inlet speed U and pressure by U^2 per simulation.
Inputs and outputs keep the same normalised units as every other model.
"""
from __future__ import annotations

import torch
import torch.nn as nn

FEATURE_SCALES = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
N_EXTRA = len(FEATURE_SCALES) + 1


class NearWall(nn.Module):
    def __init__(self, base: nn.Module, delta: float = 1e-4, dynamic: bool = True):
        super().__init__()
        self.base, self.delta, self.dynamic = base, delta, dynamic
        self.pointwise = getattr(base, "pointwise", False)
        self.register_buffer("y_mean", torch.zeros(4))
        self.register_buffer("y_std", torch.ones(4))

    def set_stats(self, norm):
        self.y_mean.copy_(norm.y_mean)
        self.y_std.copy_(norm.y_std)

    def _scales(self, raw_x):
        """Physical size of one unit of network output, (N, 4), and the wall distance."""
        d = raw_x[:, 4:5].clamp(min=0)
        g = d / (d + self.delta)
        std = self.y_std.expand(len(d), 4)
        u_ref, p_ref = std[:, :2], std[:, 2:3]
        if self.dynamic:  # constants keep the average loss weights close to the global scaling
            U = raw_x[:, 2:4].norm(dim=1, keepdim=True)
            u_ref, p_ref = (0.6 * U).expand(-1, 2), U**2
        return torch.cat([u_ref * g, p_ref, std[:, 3:]], 1), d

    def forward(self, batch):
        raw = batch["raw_x"]
        with torch.autocast(raw.device.type, enabled=False):
            scale, d = self._scales(raw)
            U = raw[:, 2:4].norm(dim=1, keepdim=True)
            feats = [d / (d + s) for s in FEATURE_SCALES] + [torch.log(U / 50.0)]
            x = torch.cat([batch["x"], *feats], 1)
        out = self.base({**batch, "x": x}).float()
        offset = torch.cat([torch.zeros_like(self.y_mean[:2]), self.y_mean[2:]])
        if self.dynamic:
            offset = torch.cat([offset[:2], torch.zeros_like(offset[2:3]), offset[3:]])
        return (out * scale + offset - self.y_mean) / self.y_std

    def error_weight(self, batch):
        """Multiply (pred - y) by this to get the error in network-output units."""
        scale, d = self._scales(batch["raw_x"])
        w = (self.y_std / scale.clamp(min=1e-12)).clamp(max=200.0)
        return torch.where((d <= 0) & (torch.arange(4, device=d.device) < 2), torch.zeros_like(w), w)
