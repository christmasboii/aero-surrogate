"""Prototype: gradient-based airfoil design through the trained near-wall Transolver.

    python -m aerosurrogate.design --ckpt runs/transolver_nearwall_full_s0/model.pt

Maximises CL/CD over the NACA 4-digit parameters (camber m %, camber position p /10, thickness t %)
at the speed and angle of attack of a dataset airfoil. The inputs for a new shape come from bending
that airfoil's mesh: each node follows its nearest surface node, fading out away from the wall.
Every step is differentiable, so d(CL/CD)/d(m, p, t) comes from autograd.

The result is a surrogate prediction. It must be checked in OpenFOAM before anyone believes it:
an optimiser seeks out model errors, and pressure drag is this model's weakest output.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .data import Normalizer
from .models import build_model

NU = 1.56e-5  # kinematic viscosity of air at 298 K, as in the dataset
LOW, HIGH = (0.5, 2.0, 10.0), (6.5, 6.5, 19.0)  # inside the training range; thickness floor for structure


def naca4(xc, side, theta):
    """Surface points for chord stations xc in [0, 1]; side is +1 (upper) or -1 (lower)."""
    m, p, t = theta[0] / 100, theta[1] / 10, theta[2] / 100
    yt = 5 * t * (0.2969 * xc.sqrt() - 0.1260 * xc - 0.3516 * xc**2 + 0.2843 * xc**3 - 0.1036 * xc**4)
    front = xc < p
    yc = torch.where(front, m / p**2 * (2 * p * xc - xc**2), m / (1 - p) ** 2 * (1 - 2 * p + 2 * p * xc - xc**2))
    slope = torch.where(front, 2 * m / p**2 * (p - xc), 2 * m / (1 - p) ** 2 * (p - xc))
    c = 1 / (1 + slope**2).sqrt()
    return torch.stack([xc - side * yt * slope * c, yc + side * yt * c], -1)


def _nearest(points: np.ndarray, targets: np.ndarray, chunk: int = 2000):
    """Distance to and index of the nearest target for every point."""
    a, b = (torch.tensor(np.asarray(q, dtype=np.float64)) for q in (points, targets))
    best = [torch.cdist(c, b, compute_mode="donot_use_mm_for_euclid_dist").min(1) for c in a.split(chunk)]
    return torch.cat([r.values for r in best]).numpy(), torch.cat([r.indices for r in best]).numpy()


class MorphedMesh:
    """A dataset mesh that can be bent to other NACA 4-digit shapes."""

    def __init__(self, arr: np.ndarray, theta0, device="cpu"):
        surf = arr[:, 11] > 0.5
        self.u_inf = torch.tensor(arr[0, 2:4], dtype=torch.float64, device=device)
        self.theta0 = torch.tensor(theta0, dtype=torch.float64, device=device)
        # Chord station and side of every surface node, from a dense sampling of the base shape.
        xc = (1 - np.cos(np.linspace(0, np.pi, 40001))) / 2
        stations, sides = np.tile(xc, 2), np.repeat([1.0, -1.0], len(xc))
        curve = naca4(torch.tensor(stations), torch.tensor(sides), torch.tensor(theta0, dtype=torch.float64))
        dist, k = _nearest(arr[surf, :2], curve.numpy())
        self.fit_error = float(dist.max())
        st, sd = stations[k], sides[k]
        order = np.lexsort((np.where(sd > 0, -st, st), -sd))  # upper TE to LE, lower LE to TE
        pos = arr[surf, :2][order].astype(np.float64)
        vol = arr[~surf]
        _, near = _nearest(vol[:, :2], pos)
        t = lambda a, dt=torch.float64: torch.tensor(a, dtype=dt, device=device)
        self.xc, self.side, self.surf0 = t(st[order]), t(sd[order]), t(pos)
        self.vol0, self.d0 = t(vol[:, :2]), t(vol[:, 4])
        self.vol_orig, self.u0 = self.vol0, self.u_inf  # as in the dataset, for set_flow
        self.near = t(near, torch.long)
        self.base_curve = naca4(self.xc, self.side, self.theta0)
        self.normals0 = arr[surf, 5:7][order]

    def set_flow(self, speed: float, aoa_deg: float):
        """Change the inlet flow, and turn the wake refinement of the mesh to the new angle.

        Dataset meshes are dense along the wake, which leaves the trailing edge at the angle of attack.
        The model reads that density: with the wake left at the old angle, the pressure drag error on
        24 test airfoils was 7 times larger than on their own meshes; turned, it is about the same.
        """
        old = self.u0[1] / self.u0[0]
        a = np.radians(aoa_deg)
        x = (self.vol_orig[:, 0] - 1).clamp(min=0)
        off = (self.vol_orig[:, 1] - old * x) / (0.5 + 0.5 * x)
        self.vol0 = self.vol_orig.clone()
        self.vol0[:, 1] += (np.tan(a) - old) * x * torch.exp(-(off**2))
        self.u_inf = torch.tensor([speed * np.cos(a), speed * np.sin(a)], dtype=torch.float64, device=self.vol0.device)

    def sample(self, n_points: int, gen) -> torch.Tensor:
        """Random volume nodes, the same density as in training (favouring any region biases the model)."""
        return torch.randperm(len(self.vol0), generator=gen)[: n_points - len(self.surf0)].to(self.vol0.device)

    def inputs(self, theta, idx):
        """(raw_x, surface points): the 7 model inputs, surface nodes first."""
        shift = naca4(self.xc, self.side, theta) - self.base_curve
        s = self.surf0 + shift
        d0, near = self.d0[idx], self.near[idx]
        v = self.vol0[idx] + torch.exp(-((d0 / 0.5) ** 2))[:, None] * shift[near]
        # Distance to the two surface segments next to the nearest node; very close to the wall the
        # bending keeps it unchanged, and the difference of coordinates would lose precision.
        n = len(s)
        dist = torch.stack([_segment_distance(v, s[(near + a) % n], s[(near + a + 1) % n]) for a in (-1, 0)]).amin(0)
        dist = torch.where(d0 < 1e-3, d0, dist)
        edge = s.roll(-1, 0) - s
        nl = torch.stack([-edge[:, 1], edge[:, 0]], 1)  # inward, as in the dataset
        nn = nl + nl.roll(1, 0)
        nn = nn / nn.norm(dim=1, keepdim=True).clamp(min=1e-12)
        zero = torch.zeros(len(v), 2, dtype=v.dtype, device=v.device)
        raw = torch.cat([
            torch.cat([s, v]), self.u_inf.expand(n + len(v), 2),
            torch.cat([torch.zeros(n, dtype=v.dtype, device=v.device), dist])[:, None], torch.cat([nn, zero]),
        ], 1)
        return raw, s


def _segment_distance(p, a, b):
    ab = b - a
    t = (((p - a) * ab).sum(1) / (ab**2).sum(1).clamp(min=1e-18)).clamp(0, 1)
    return ((p - a - t[:, None] * ab) ** 2).sum(1).clamp(min=1e-18).sqrt()


def coefficients(model, norm, mesh: MorphedMesh, theta, idx):
    """Differentiable (CL, CD, CD pressure, CD friction) for shape theta."""
    raw, s = mesh.inputs(theta, idx)
    x = ((raw - norm.x_mean.to(raw)) / norm.x_std.to(raw)).float()
    surf = torch.arange(len(raw), device=raw.device) < len(s)
    pred = model({"x": x, "pos": raw[:, :2].float(), "surf": surf, "raw_x": raw.float()}).double()
    y = pred * norm.y_std.to(pred) + norm.y_mean.to(pred)
    layer = (mesh.d0[idx] < 1e-5).nonzero().ravel()  # sampled nodes inside the viscous sublayer
    f = len(s) + layer[torch.cdist(mesh.surf0, mesh.vol0[idx[layer]]).argmin(1)]
    slope = y[f, :2] / raw[f, 4:5]  # u / d inside the viscous sublayer
    mid = lambda q: 0.5 * (q + q.roll(-1, 0))
    edge = s.roll(-1, 0) - s
    inward = torch.stack([-edge[:, 1], edge[:, 0]], 1)
    q = 0.5 * (mesh.u_inf**2).sum()
    drag = mesh.u_inf / mesh.u_inf.norm()
    lift = torch.stack([-drag[1], drag[0]])
    fp = (mid(y[: len(s), 2:3]) * inward).sum(0) / q
    fv = (NU * mid(slope) * edge.norm(dim=1, keepdim=True)).sum(0) / q
    return (fp + fv) @ lift, (fp + fv) @ drag, fp @ drag, fv @ drag


def safe_drag(cdp, cdv, thickness):
    """Total drag with pressure drag kept above half the classic form-drag estimate (2t + 60t^4) CDf.

    Without a floor the optimiser drives the model to negative pressure drag, which is impossible in
    attached subsonic flow, and reports a lift-to-drag ratio above 300.
    """
    t = thickness / 100
    floor = 0.5 * (2 * t + 60 * t**4) * cdv
    return cdv + floor + 1e-3 * torch.nn.functional.softplus((cdp - floor) / 1e-3)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", default="data/Dataset")
    ap.add_argument("--base", default="airFoil2D_SST_42.852_2.968_4.36_4.68_15.63")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--lr", type=float, default=0.15)
    ap.add_argument("--n-points", type=int, default=32000)
    ap.add_argument("--out", default="runs/design.json")
    args = ap.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = build_model(ck["cfg"]["model"]["name"], **ck["cfg"]["model"]["kwargs"])
    model.load_state_dict(ck["model"])
    model.to(device).eval().requires_grad_(False)
    norm = Normalizer.from_state_dict(ck["norm"])
    theta0 = [float(v) for v in args.base.split("_")[4:]]
    if len(theta0) != 3:
        raise SystemExit("--base must be a NACA 4-digit case")
    mesh = MorphedMesh(np.load(Path(args.root) / "npy_cache" / f"{args.base}.npy"), theta0, device)
    print(f"base {theta0}, largest surface fit error {mesh.fit_error:.1e} chords", flush=True)

    @torch.no_grad()
    def score(theta, n=5):  # mean over fixed point samples, the same ones for every shape
        theta = torch.as_tensor(theta, dtype=torch.float64, device=device)
        r = [torch.stack(coefficients(model, norm, mesh, theta, mesh.sample(args.n_points, torch.Generator().manual_seed(1000 + k)))) for k in range(n)]
        cl, cd, cdp, cdv = torch.stack(r).mean(0).tolist()
        return {"theta": [round(v, 3) for v in theta.tolist()], "cl": cl, "cd": cd, "cdp": cdp, "cdv": cdv, "l_over_d": cl / cd,
                "l_over_d_safe": cl / float(safe_drag(torch.tensor(cdp), torch.tensor(cdv), theta[2].cpu()))}

    lo, hi = (torch.tensor(v, dtype=torch.float64, device=device) for v in (LOW, HIGH))
    start = torch.tensor(theta0, dtype=torch.float64, device=device).clamp(lo + 0.05, hi - 0.05)
    z = torch.logit((start - lo) / (hi - lo)).requires_grad_(True)

    # Autograd against central differences on one fixed point sample.
    idx = mesh.sample(args.n_points, torch.Generator().manual_seed(0))
    ld = lambda th: (lambda c: c[0] / c[1])(coefficients(model, norm, mesh, th, idx))
    th = start.clone().requires_grad_(True)
    grad = torch.autograd.grad(ld(th), th)[0].tolist()
    with torch.no_grad():
        fd = [((ld(start + e) - ld(start - e)) / 0.1).item() for e in 0.05 * torch.eye(3, dtype=torch.float64, device=device)]
    print("d(L/D)/d(m, p, t): autograd", np.round(grad, 3), "finite differences", np.round(fd, 3), flush=True)

    base, history, t0 = score(theta0), [], time.time()
    print("base", json.dumps(base), flush=True)
    opt, gen = torch.optim.Adam([z], lr=args.lr), torch.Generator().manual_seed(0)
    for step in range(args.steps):
        theta = lo + (hi - lo) * torch.sigmoid(z)
        cl, _, cdp, cdv = coefficients(model, norm, mesh, theta, mesh.sample(args.n_points, gen))
        cd = safe_drag(cdp, cdv, theta[2])
        opt.zero_grad()
        (-cl / cd).backward()
        opt.step()
        history.append([*theta.tolist(), cl.item(), cd.item()])
        if step % 5 == 0 or step == args.steps - 1:
            print(step, np.round(history[-1], 4).tolist(), flush=True)
    best = score((lo + (hi - lo) * torch.sigmoid(z)).detach())
    print("optimised", json.dumps(best), f"{time.time() - t0:.0f} s", flush=True)
    Path(args.out).write_text(json.dumps({"base_case": args.base, "base": base, "optimised": best, "gradient": grad,
                                          "finite_differences": fd, "bounds": [LOW, HIGH], "history": history}, indent=2))


if __name__ == "__main__":
    main()
