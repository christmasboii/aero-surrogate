"""Evaluate a model on a test set: field MSEs, force-coefficient errors, rank correlation, speed.

    python -m aerosurrogate.evaluate --ckpt runs/transolver_full_s0/model.pt --root data/Dataset --task full

Add --official for total CL/CD (pressure + wall shear) from the airfrans library, a few minutes more.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from .data import Normalizer, SimDataset, load_airfrans, load_force_weights
from .metrics import coeffs_from_sample, coeffs_from_weights, field_errors, relative_error, spearman


@torch.no_grad()
def evaluate(model, ds: SimDataset, norm: Normalizer, device) -> dict[str, float]:
    model.eval()
    agg: dict[str, list[float]] = {}
    cl_t, cl_p, cd_t, cd_p, times = [], [], [], [], []
    for i in range(len(ds)):
        b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in ds[i].items()}
        if device.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        pred_n = model(b).float()
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
        for k, v in field_errors(pred_n, b["y"], b["surf"]).items():
            agg.setdefault(k, []).append(v)
        raw_x = b["raw_x"].cpu().numpy()
        surf = b["surf"].cpu().numpy()
        p_true = norm.y_inv(b["y"])[:, 2].cpu().numpy()
        p_pred = norm.y_inv(pred_n)[:, 2].cpu().numpy()
        if surf.sum() > 2:
            if ds.weights is not None:
                a, c = coeffs_from_weights(ds.weights[i], p_true[surf], raw_x[0, 2:4])
                pa, pc = coeffs_from_weights(ds.weights[i], p_pred[surf], raw_x[0, 2:4])
            else:
                a, c = coeffs_from_sample(raw_x, p_true, surf)
                pa, pc = coeffs_from_sample(raw_x, p_pred, surf)
            cl_t.append(a), cd_t.append(c), cl_p.append(pa), cd_p.append(pc)
    out = {k: float(np.mean(v)) for k, v in agg.items()}
    if cl_t:
        out["cl_rel_err_median"] = float(np.median([relative_error(p, t) for p, t in zip(cl_p, cl_t)]))
        out["cdp_rel_err_median"] = float(np.median([relative_error(p, t) for p, t in zip(cd_p, cd_t)]))
        if len(cl_t) > 2:
            out["cl_spearman"] = spearman(cl_p, cl_t)
            out["cdp_spearman"] = spearman(cd_p, cd_t)
        out["cl_abs_err_median"] = float(np.median(np.abs(np.subtract(cl_p, cl_t))))
        out["cdp_abs_err_median"] = float(np.median(np.abs(np.subtract(cd_p, cd_t))))
    out["infer_ms_median"] = 1000 * float(np.median(times))
    return out


@torch.no_grad()
def official_coefficients(model, ds: SimDataset, norm: Normalizer, device, root: str) -> dict[str, float]:
    """Total CL/CD from `airfrans.Simulation.force_coefficient`, predicted fields vs reference fields.

    Velocity is set to zero on the wall (no slip) before the wall shear is computed.
    """
    import airfrans as af

    model.eval()
    ref, pred = [], []
    for i in range(len(ds)):
        b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in ds[i].items()}
        y = norm.y_inv(model(b).float()).cpu().numpy().astype(np.float64)
        s = af.Simulation(root=root, name=ds.names[i])
        y[s.surface, :2] = 0.0
        (cd, _, _), (cl, _, _) = s.force_coefficient()
        s.velocity, s.pressure = y[:, :2], y[:, 2:3]
        (pcd, _, _), (pcl, _, _) = s.force_coefficient()
        ref.append((float(cl), float(cd)))
        pred.append((float(pcl), float(pcd)))
    ref, pred = np.array(ref), np.array(pred)
    out = {}
    for j, k in enumerate(("cl", "cd")):
        rel = np.abs(pred[:, j] - ref[:, j]) / np.abs(ref[:, j])
        out[f"official_{k}_rel_err_median"] = float(np.median(rel))
        out[f"official_{k}_rel_err_mean"] = float(rel.mean())
        out[f"official_{k}_spearman"] = spearman(pred[:, j], ref[:, j])
    return out


def main(argv=None):
    from .models import build_model

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--task", default="full")
    ap.add_argument("--official", action="store_true", help="also compute total CL/CD with airfrans")
    ap.add_argument("--out", help="write the scores to this JSON file")
    args = ap.parse_args(argv)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg["model"]["name"], **cfg["model"].get("kwargs", {}))
    model.load_state_dict(ck["model"])
    model.to(device)
    norm = Normalizer.from_state_dict(ck["norm"])
    sims, names = load_airfrans(args.root, args.task, train=False)
    ds = SimDataset(sims, norm, names=names, weights=load_force_weights(args.root, names))
    scores = evaluate(model, ds, norm, device)
    if args.official:
        scores.update(official_coefficients(model, ds, norm, device, args.root))
    print(json.dumps(scores, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(scores, f, indent=2)


if __name__ == "__main__":
    main()
