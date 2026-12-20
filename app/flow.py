"""Predict and draw the flow around any NACA 4-digit airfoil with one or more trained models."""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.path import Path as Outline
from matplotlib.tri import Triangulation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aerosurrogate.design import MorphedMesh, coefficients, naca4  # noqa: E402
from aerosurrogate.evaluate import predict  # noqa: E402
from aerosurrogate.uncertainty import load_model  # noqa: E402

INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e4e4e4", "#257de0", "#f47230"
DIVERGING = LinearSegmentedColormap.from_list("d", ["#0e3d7e", "#257de0", "#9dc8f7", "#efefef", "#f5aaa9", "#dc3c3d", "#7d1718"])
SEQUENTIAL = LinearSegmentedColormap.from_list("s", ["#cce3fd", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"])
N_POINTS = 32000  # the point density the models were trained on


class FlowPredictor:
    def __init__(self, ckpts, root="data/Dataset", device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.members = [load_model(p, self.device) for p in ckpts]
        self.cache = Path(root) / "npy_cache"
        names = [p.stem for p in self.cache.glob("airFoil2D_SST_*.npy")]
        self.bases = {n: [float(v) for v in n.split("_")[4:]] for n in names if len(n.split("_")) == 7}
        if not self.bases:
            raise FileNotFoundError(f"no prepared airfoils in {self.cache}; run scripts/download_airfrans.py first")

    @lru_cache(maxsize=4)
    def _mesh(self, name):
        return MorphedMesh(np.load(self.cache / f"{name}.npy"), self.bases[name], self.device)

    def _nearest_base(self, m, p, t):
        # Thickness and camber move the mesh the most, so start from the dataset airfoil closest in those.
        usable = {n: b for n, b in self.bases.items() if b[1] > 1}
        return min(usable, key=lambda n: abs(usable[n][2] - t) + 1.5 * abs(usable[n][0] - m) + 0.5 * abs(usable[n][1] - p))

    @torch.no_grad()
    def run(self, m, p, t, speed, aoa):
        mesh = self._mesh(self._nearest_base(m, p, t))
        mesh.set_flow(speed, aoa)
        theta = torch.tensor([m, p, t], dtype=torch.float64, device=self.device)
        raw, s = mesh.inputs(theta, torch.arange(len(mesh.vol0), device=self.device))
        surf = torch.arange(len(raw), device=self.device) < len(s)
        fields, coefs = [], []
        for model, norm in self.members:
            b = {"x": ((raw - norm.x_mean.to(raw)) / norm.x_std.to(raw)).float(), "pos": raw[:, :2].float(),
                 "surf": surf, "raw_x": raw.float()}
            fields.append(norm.y_inv(predict(model, b, N_POINTS)).cpu().numpy())
            c = [torch.stack(coefficients(model, norm, mesh, theta, mesh.sample(N_POINTS, torch.Generator().manual_seed(k))))
                 for k in range(4)]
            coefs.append(torch.stack(c).mean(0).cpu().numpy())
        return {"xy": raw[:, :2].cpu().numpy(), "n_surf": len(s), "fields": np.stack(fields), "coefs": np.array(coefs),
                "speed": speed, "aoa": aoa, "theta": (m, p, t)}


def warnings_for(r) -> list[str]:
    out = []
    cl, cd, cdp, _ = r["coefs"].mean(0)
    if cdp < 0:
        out.append("Pressure drag came out negative, which is physically impossible here. Do not trust the drag or lift-to-drag value.")
    if not 31 <= r["speed"] <= 94 or not -5 <= r["aoa"] <= 15:
        out.append("This speed or angle is outside what the model was trained on.")
    if r["aoa"] > 12:
        out.append("Near stall, the steady simulations the model learned from are less reliable themselves.")
    return out


def _style(ax):
    ax.set_facecolor("white")
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)


def draw_fields(r, shown=26000) -> Figure:
    xy, n, y = r["xy"], r["n_surf"], r["fields"].mean(0)
    q = 0.5 * r["speed"] ** 2
    near = np.flatnonzero((xy[:, 0] > -0.4) & (xy[:, 0] < 1.7) & (np.abs(xy[:, 1]) < 0.65))
    near = near[near >= n]
    if len(near) > shown:
        near = np.random.default_rng(0).choice(near, shown, replace=False)
    idx = np.concatenate([np.arange(n), near])
    tri = Triangulation(*xy[idx].T)
    body = Outline(xy[:n])
    tri.set_mask(body.contains_points(xy[idx][tri.triangles].mean(1)))
    fig = Figure(figsize=(12, 4.2), facecolor="white", constrained_layout=True)
    speed = np.linalg.norm(y[idx, :2], axis=1) / r["speed"]
    speed[:n] = 0
    cp = y[idx, 2] / q
    panels = (("Pressure coefficient (red pushes, blue pulls)", cp, DIVERGING,
               TwoSlopeNorm(0, min(np.percentile(cp, 0.5), -0.1), max(np.percentile(cp, 99.5), 0.1))),
              ("Air speed / incoming speed", speed, SEQUENTIAL, Normalize(0, np.percentile(speed, 99.8))))
    for ax, (title, v, cmap, scale) in zip(fig.subplots(1, 2), panels):
        im = ax.tripcolor(tri, v, cmap=cmap, norm=scale, shading="gouraud", rasterized=True)
        ax.fill(*xy[:n].T, color="white", ec=INK, lw=0.8)
        ax.set(xlim=(-0.35, 1.6), ylim=(-0.55, 0.55), aspect="equal")
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        _style(ax)
        fig.colorbar(im, ax=ax, shrink=0.85).ax.tick_params(colors=MUTED, labelsize=9)
    return fig


def draw_surface(r) -> Figure:
    xy, n = r["xy"], r["n_surf"]
    cp = r["fields"][:, :n, 2] / (0.5 * r["speed"] ** 2)
    top = naca_side(r)
    fig = Figure(figsize=(6, 4.2), facecolor="white", constrained_layout=True)
    ax = fig.subplots()
    ax.grid(color=GRID, lw=0.7)
    for mask, colour, label in ((top, BLUE, "Upper side"), (~top, ORANGE, "Lower side")):
        o = np.flatnonzero(mask)[np.argsort(xy[:n][mask, 0])]
        ax.plot(xy[o, 0], cp.mean(0)[o], color=colour, lw=2, label=label)
        if len(cp) > 1:
            ax.fill_between(xy[o, 0], cp[:, o].min(0), cp[:, o].max(0), color=colour, alpha=0.25, lw=0)
    ax.invert_yaxis()
    ax.set_xlabel("Distance along the airfoil (nose to tail)", color=MUTED)
    ax.set_title("Pressure coefficient on the surface (suction upwards)", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, labelcolor=INK)
    _style(ax)
    return fig


def naca_side(r):
    """True for surface nodes on the upper side: above the camber line."""
    xy, n = r["xy"][: r["n_surf"]], r["n_surf"]
    x = torch.tensor(np.clip(xy[:, 0], 0, 1))
    th = torch.tensor([*r["theta"][:2], 0.0], dtype=torch.float64)
    return xy[:, 1] >= naca4(x, torch.ones(n, dtype=torch.float64), th)[:, 1].numpy()
