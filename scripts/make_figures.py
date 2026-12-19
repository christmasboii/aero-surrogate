"""README figures: OpenFOAM against the near-wall Transolver on the typical, best and worst test airfoil.

    python scripts/make_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import airfrans as af
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm

from aerosurrogate.data import Normalizer, SimDataset, load_airfrans, load_force_weights
from aerosurrogate.evaluate import predict
from aerosurrogate.metrics import coeffs_from_weights
from aerosurrogate.models import build_model

ROOT, CKPT, OUT = "data/Dataset", "runs/transolver_nearwall_full_s0/model.pt", Path("docs/figures")
INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e4e4e4", "#257de0", "#f47230"
DIVERGING = LinearSegmentedColormap.from_list("d", ["#0e3d7e", "#257de0", "#9dc8f7", "#efefef", "#f5aaa9", "#dc3c3d", "#7d1718"])
SEQUENTIAL = LinearSegmentedColormap.from_list("s", ["#cce3fd", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"])


def main():
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK,
                         "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": MUTED})
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = build_model(ck["cfg"]["model"]["name"], **ck["cfg"]["model"]["kwargs"])
    model.load_state_dict(ck["model"])
    model.to(dev).eval()
    norm = Normalizer.from_state_dict(ck["norm"])
    sims, names = load_airfrans(ROOT, "full", train=False)
    W, ds = load_force_weights(ROOT, names), SimDataset(sims, norm, names=names)

    def run(i):
        b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ds[i].items()}
        return norm.y_inv(predict(model, b, 32000)).cpu().numpy()

    cl = []
    with torch.no_grad():
        for i, s in enumerate(sims):
            surf, u = np.asarray(s[:, 11]) > 0.5, np.asarray(s[0, 2:4])
            cl.append([coeffs_from_weights(W[i], q, u)[0] for q in (np.asarray(s[surf, 9]), run(i)[surf, 2])])
    cl = np.array(cl)
    rel = np.abs(cl[:, 1] - cl[:, 0]) / np.abs(cl[:, 0])
    order = np.argsort(rel)
    picks = {"typical": order[len(order) // 2], "best": order[0], "worst": order[-1]}
    (OUT / "cases.json").write_text(json.dumps(
        {k: {"name": names[i], "cl_openfoam": cl[i, 0], "cl_model": cl[i, 1], "rel_err": rel[i]} for k, i in picks.items()}, indent=2))

    cp_fig, cp_axes = plt.subplots(1, 3, figsize=(13, 4.3))
    for ax, (kind, i) in zip(cp_axes, picks.items()):
        sim = af.Simulation(root=ROOT, name=names[i])
        y, U = run(i), float(sim.inlet_velocity)
        aoa = np.degrees(float(sim.angle_of_attack))
        quads = np.asarray(sim.internal.cells).reshape(-1, 5)[:, 1:]
        xy = sim.position
        c = xy[quads].mean(1)
        quads = quads[(c[:, 0] > -0.35) & (c[:, 0] < 1.55) & (np.abs(c[:, 1]) < 0.6)]
        tri = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
        q = 0.5 * U**2
        fields = (("Pressure coefficient", sim.pressure[:, 0] / q, y[:, 2] / q, DIVERGING),
                  ("Speed / inlet speed", np.linalg.norm(sim.velocity, axis=1) / U, np.linalg.norm(y[:, :2], axis=1) / U, SEQUENTIAL))
        fig, axes = plt.subplots(2, 3, figsize=(13, 6.6), constrained_layout=True)
        fig.suptitle(f"{kind.capitalize()} test airfoil by lift error: lift {cl[i, 0]:.3f} in OpenFOAM, {cl[i, 1]:.3f} predicted"
                     f"   ({U:.0f} m/s, {aoa:.1f}° angle of attack)", x=0.01, ha="left", fontsize=13, weight="bold")
        for row, (label, true, pred, cmap) in zip(axes, fields):
            shown = np.unique(tri)
            lo, hi = np.percentile(true[shown], [0.5, 99.5])
            scale = TwoSlopeNorm(0, min(lo, -0.1), max(hi, 0.1)) if cmap is DIVERGING else Normalize(0, hi)
            err = pred - true
            e = max(np.percentile(np.abs(err[shown]), 99.5), 1e-3)
            for a, title, v, cm, nm in ((row[0], f"{label}, OpenFOAM", true, cmap, scale), (row[1], f"{label}, Transolver", pred, cmap, scale),
                                        (row[2], "Transolver minus OpenFOAM", err, DIVERGING, Normalize(-e, e))):
                im = a.tripcolor(xy[:, 0], xy[:, 1], tri, v, cmap=cm, norm=nm, shading="gouraud", rasterized=True)
                a.set(aspect="equal", xlim=(-0.3, 1.5), ylim=(-0.55, 0.55), xticks=[], yticks=[])
                a.set_title(title, loc="left", fontsize=10)
                a.spines[:].set_visible(False)
                if a is not row[0]:
                    fig.colorbar(im, ax=a, shrink=0.85, pad=0.01).outline.set_visible(False)
        fig.savefig(OUT / f"fields_{kind}.png", dpi=130)
        plt.close(fig)

        surf = sim.surface
        ax.plot(xy[surf, 0], sim.pressure[surf, 0] / q, ".", color=BLUE, markersize=5, label="OpenFOAM")
        ax.plot(xy[surf, 0], y[surf, 2] / q, ".", color=ORANGE, markersize=1.8, label="Transolver")
        ax.invert_yaxis()
        ax.set_title(f"{kind.capitalize()}: lift {cl[i, 0]:.3f}, predicted {cl[i, 1]:.3f}", loc="left", fontsize=11, weight="bold")
        ax.set_xlabel("position along chord")
        ax.grid(axis="y", color=GRID)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0)
    cp_axes[0].set_ylabel("surface pressure coefficient (suction up)")
    cp_axes[0].legend(frameon=False, markerscale=2)
    cp_fig.tight_layout()
    cp_fig.savefig(OUT / "cp_surface.png", dpi=130)
    print(json.dumps(json.loads((OUT / "cases.json").read_text()), indent=1))


if __name__ == "__main__":
    main()
