"""Pressure lift and drag error by inlet speed on the AirfRANS `reynolds` task (quick: a sample of test airfoils).

    python scripts/score_by_speed.py runs/a/model.pt [runs/b/model.pt ...] [--n 90]
"""
import argparse

import numpy as np
import torch

from aerosurrogate.data import SimDataset, load_airfrans, load_force_weights
from aerosurrogate.evaluate import predict
from aerosurrogate.metrics import coeffs_from_weights
from aerosurrogate.uncertainty import load_model

ap = argparse.ArgumentParser()
ap.add_argument("ckpts", nargs="+")
ap.add_argument("--n", type=int, default=90)
args = ap.parse_args()
sims, names = load_airfrans("data/Dataset", "reynolds", train=False)
speed = np.array([float(n.split("_")[2]) for n in names])
order = np.argsort(speed)
pick = order[np.linspace(0, len(order) - 1, min(args.n, len(order))).astype(int)]
sims, names, speed = [sims[i] for i in pick], [names[i] for i in pick], speed[pick]
W, dev = load_force_weights("data/Dataset", names), torch.device("cuda" if torch.cuda.is_available() else "cpu")
bins = [("31-39", speed < 39), ("39-47", (speed >= 39) & (speed < 47)), ("78-86", (speed > 77) & (speed < 86)), ("86-94", speed >= 86)]
print("airfoils per speed range", {k: int(m.sum()) for k, m in bins}, "outside all ranges", int((~np.any([m for _, m in bins], 0)).sum()))
for path in args.ckpts:
    model, norm = load_model(path, dev)
    ds, rows = SimDataset(sims, norm, names=names), []
    with torch.no_grad():
        for i in range(len(ds)):
            b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ds[i].items()}
            s, u = b["surf"].cpu().numpy(), b["raw_x"][0, 2:4].cpu().numpy()
            p = [norm.y_inv(q)[:, 2].cpu().numpy()[s] for q in (b["y"], predict(model, b, 32000))]
            rows.append([c for q in p for c in coeffs_from_weights(W[i], q, u)])
    r = np.array(rows)
    print(path)
    for k, m in bins:
        e = np.abs(r[m, 2:] - r[m, :2]) / np.abs(r[m, :2])
        print(f"  {k} m/s: lift {100 * np.median(e[:, 0]):.2f}%  pressure drag {100 * np.median(e[:, 1]):.1f}%"
              f"  mean signed drag error {np.mean(r[m, 3] - r[m, 1]):+.5f}")
