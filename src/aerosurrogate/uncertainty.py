"""Does an ensemble know when it is wrong?

    python -m aerosurrogate.uncertainty --ckpts runs/a_s0/model.pt runs/a_s1/model.pt runs/a_s2/model.pt

Trains nothing. Every member predicts every test airfoil; the mean is the prediction and the standard
deviation between members is the uncertainty. Reported for lift, drag and the pressure field:
  spearman       rank correlation between uncertainty and actual error (0 = useless, 1 = perfect)
  error_kept80   mean error on the 80% most certain airfoils, relative to all of them (below 1 is good)
  coverage       share of airfoils whose true value lies in the 90% interval. The raw one uses a normal
                 distribution; the calibrated one scales the width on half the airfoils and is scored
                 on the other half, averaged over random halves.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import Normalizer, SimDataset, load_airfrans
from .evaluate import predict
from .metrics import spearman
from .models import build_model

COEFS = ("cl", "cd", "cdp", "cdv")


def load_model(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ck["cfg"]["model"]["name"], **ck["cfg"]["model"].get("kwargs", {}))
    model.load_state_dict(ck["model"])
    return model.to(device).eval().requires_grad_(False), Normalizer.from_state_dict(ck["norm"])


def interval_coverage(err, std, level=0.9, repeats=200, seed=0):
    """(raw, calibrated, median calibrated half-width) for the interval mean +- width."""
    err, std = np.abs(err), np.maximum(std, 1e-12)
    raw = float((err <= 1.645 * std).mean()) if level == 0.9 else float("nan")
    rng, n, cov, width = np.random.default_rng(seed), len(err), [], []
    for _ in range(repeats):
        p = rng.permutation(n)
        a, b = p[: n // 2], p[n // 2:]
        score = np.sort(err[a] / std[a])
        k = min(int(np.ceil((len(a) + 1) * level)), len(a)) - 1  # split conformal
        cov.append((err[b] <= score[k] * std[b]).mean())
        width.append(np.median(score[k] * std[b]))
    return raw, float(np.mean(cov)), float(np.mean(width))


def summarise(err, std) -> dict:
    err, std = np.abs(np.asarray(err)), np.asarray(std)
    keep = np.argsort(std)[: int(0.8 * len(std))]
    raw, cal, width = interval_coverage(err, std)
    return {"spearman": spearman(std, err), "error_kept80": float(err[keep].mean() / err.mean()),
            "coverage90_raw": raw, "coverage90_calibrated": cal, "calibrated_half_width_median": width}


@torch.no_grad()
def collect(ckpts, root, task, device, n_points=32000, limit=None, speed_edges=None) -> dict[str, np.ndarray]:
    """With `speed_edges`, score the slowest and fastest TRAINING airfoils (pseudo out-of-distribution)."""
    import airfrans as af

    members = [load_model(p, device) for p in ckpts]
    if speed_edges:
        from .train import speed_edge_split

        sims, names = load_airfrans(root, task, train=True)
        lo, hi = speed_edge_split(names, speed_edges)
        sims, names = [sims[i] for i in lo + hi], [names[i] for i in lo + hi]
    else:
        sims, names = load_airfrans(root, task, train=False)
    sims, names = sims[:limit], names[:limit]
    scale = members[0][1].y_std.numpy()  # one common scale for field errors
    ds = SimDataset(sims, members[0][1], names=names)
    coef, field = [], []
    for i, name in enumerate(names):
        item = ds[i]
        raw_x, y_true = item["raw_x"], members[0][1].y_inv(item["y"]).numpy()
        preds = []
        for model, norm in members:
            b = {"x": norm.x(raw_x), "pos": item["pos"], "surf": item["surf"], "raw_x": raw_x}
            b = {k: v.to(device) for k, v in b.items()}
            preds.append(norm.y_inv(predict(model, b, n_points)).cpu().numpy())
        preds = np.stack(preds)
        sim = af.Simulation(root=root, name=name)
        row = []
        for y in [None, *preds]:
            if y is not None:
                y = y.astype(np.float64)
                y[sim.surface, :2] = 0.0
                sim.velocity, sim.pressure = y[:, :2], y[:, 2:3]
            (cd, cdp, cdv), (cl, _, _) = sim.force_coefficient()
            row.append([float(c) for c in (cl, cd, cdp, cdv)])
        coef.append(row)
        std, err = preds.std(0, ddof=1) / scale, (preds.mean(0) - y_true) / scale
        pick = np.random.default_rng(i).choice(len(err), 2000, replace=False)
        field.append(np.stack([std[pick, 2], np.abs(err[pick, 2])], 1))
        if (i + 1) % 20 == 0:
            print(f"{i + 1}/{len(names)}", flush=True)
    return {"names": np.array(names), "coef": np.array(coef), "field_p": np.array(field)}


def report(d) -> dict:
    """coef: (airfoil, reference then members, coefficient)."""
    ref, mem = d["coef"][:, 0], d["coef"][:, 1:]
    mean, std = mem.mean(1), mem.std(1, ddof=1)
    out = {"airfoils": len(ref), "members": mem.shape[1]}
    for j, k in enumerate(COEFS):
        rel = lambda p: float(np.median(np.abs(p - ref[:, j]) / np.abs(ref[:, j])))
        single = [rel(mem[:, m, j]) for m in range(mem.shape[1])]
        out[k] = {"rel_err_median_ensemble": rel(mean[:, j]), "rel_err_median_members": single,
                  "rel_err_median_spread": float(np.std(single, ddof=1)),
                  "rank_ensemble": spearman(mean[:, j], ref[:, j]),
                  "rank_members": [spearman(mem[:, m, j], ref[:, j]) for m in range(mem.shape[1])],
                  **summarise(mean[:, j] - ref[:, j], std[:, j])}
    f = d["field_p"]
    out["pressure_field"] = {"spearman_points": spearman(f[..., 0].ravel(), f[..., 1].ravel()),
                             "spearman_airfoils": spearman(f[..., 0].mean(1), f[..., 1].mean(1))}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--root", default="data/Dataset")
    ap.add_argument("--task", default="full")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--speed_edges", type=float, default=None,
                    help="score the slowest and fastest fraction of the training airfoils instead of the test set")
    ap.add_argument("--out", default="runs/uncertainty_full")
    args = ap.parse_args(argv)
    if len(args.ckpts) < 2:
        raise SystemExit("an ensemble needs at least two checkpoints")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = collect(args.ckpts, args.root, args.task, device, limit=args.limit, speed_edges=args.speed_edges)
    np.savez(args.out + ".npz", **d)
    out = report(d) | {"ckpts": args.ckpts, "task": args.task, "speed_edges": args.speed_edges}
    Path(args.out + ".json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
