"""Bend the mesh of an AirfRANS OpenFOAM case to another NACA 4-digit shape.

    python scripts/morph_openfoam.py <case folder> <output points.gz> <m> <p> <t>

Every mesh point follows the closest place on the airfoil surface (interpolated along the surface, so
thin wall layers stay in order) and the movement fades out away from the wall, as in design.py.
"""
import gzip
import re
import sys
from pathlib import Path

import numpy as np
import torch

from aerosurrogate.design import MorphedMesh, naca4


def main(case, out, *theta):
    case = Path(case)
    raw = gzip.open(case / "constant/polyMesh/points.gz", "rt").read()
    head = re.search(r"\n(\d+)\s*\n\(\n", raw)
    if "ascii" not in raw[:1200] or not head:
        raise SystemExit("expected an ascii points file")
    n = int(head[1])
    body = raw[head.end():].split("\n)", 1)[0]
    pts = np.array(body.replace("(", " ").replace(")", " ").split(), dtype=np.float64).reshape(n, 3)
    theta0 = [float(v) for v in case.name.split("_")[4:]]
    mesh = MorphedMesh(np.load(Path("data/Dataset/npy_cache") / f"{case.name}.npy"), theta0)
    s = mesh.surf0
    shift = naca4(mesh.xc, mesh.side, torch.tensor([float(v) for v in theta], dtype=torch.float64)) - mesh.base_curve
    a, b, da, db = s, s.roll(-1, 0), shift, shift.roll(-1, 0)
    ab = b - a
    new = pts.copy()
    for i in range(0, n, 4000):
        p = torch.tensor(pts[i:i + 4000, :2])
        t = (((p[:, None] - a) * ab).sum(-1) / (ab**2).sum(-1).clamp(min=1e-18)).clamp(0, 1)
        d = (p[:, None] - a - t[..., None] * ab).norm(dim=-1)
        d, k = d.min(1)
        t = t.gather(1, k[:, None])
        move = (1 - t) * da[k] + t * db[k]
        new[i:i + 4000, :2] += (torch.exp(-((d / 0.5) ** 2))[:, None] * move).numpy()
    with gzip.open(out, "wt", newline="\n") as f:
        f.write(raw[: head.end()] + "\n".join("(%.16g %.16g %.16g)" % tuple(q) for q in new) + "\n)\n")
    print(f"{n} points, largest move {np.abs(new - pts).max():.4f} chords, fit error {mesh.fit_error:.1e}")


if __name__ == "__main__":
    main(*sys.argv[1:])
