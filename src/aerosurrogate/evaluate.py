"""Evaluate a model on a test set: field MSEs, force-coefficient errors, rank correlation, speed.

    python -m aerosurrogate.evaluate --ckpt runs/transolver_full_s0/model.pt --root data --task full
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from .data import Normalizer, SimDataset, load_airfrans
from .metrics import coeffs_from_sample, field_errors, relative_error, spearman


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
            a, c = coeffs_from_sample(raw_x, p_true, surf)
            pa, pc = coeffs_from_sample(raw_x, p_pred, surf)
            cl_t.append(a), cd_t.append(c), cl_p.append(pa), cd_p.append(pc)
    out = {k: float(np.mean(v)) for k, v in agg.items()}
    if cl_t:
        out["cl_rel_err_median"] = float(np.median([relative_error(p, t) for p, t in zip(cl_p, cl_t)]))
        out["cdp_rel_err_median"] = float(np.median([relative_error(p, t) for p, t in zip(cd_p, cd_t)]))
        if len(cl_t) > 2:
            out["cl_spearman"] = spearman(cl_p, cl_t)
    out["infer_ms_median"] = 1000 * float(np.median(times))
    return out


def main(argv=None):
    from .models import build_model

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--task", default="full")
    args = ap.parse_args(argv)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg["model"]["name"], **cfg["model"].get("kwargs", {}))
    model.load_state_dict(ck["model"])
    model.to(device)
    norm = Normalizer.from_state_dict(ck["norm"])
    sims, names = load_airfrans(args.root, args.task, train=False)
    print(json.dumps(evaluate(model, SimDataset(sims, norm, names=names), norm, device), indent=2))


if __name__ == "__main__":
    main()
