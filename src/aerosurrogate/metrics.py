"""Evaluation metrics: field errors and force coefficients.

Field errors are computed on normalised targets (comparable across channels and with papers).
Pressure-only coefficients on AirfRANS use `coeffs_from_weights`, which takes exact weights from
the airfoil mesh (data.force_weights). `pressure_force_coeffs` orders points by angle around the
centroid: fine for the synthetic circles, wrong for many thin or cambered airfoils.
For total CL/CD (pressure + wall shear) run `evaluate.py --official`.
"""
from __future__ import annotations

import numpy as np
import torch

from .data import FIELD_NAMES


def field_errors(pred_n: torch.Tensor, y_n: torch.Tensor, surf: torch.Tensor) -> dict[str, float]:
    """MSE per channel on normalised fields, split into volume and surface nodes."""
    out = {}
    for region, mask in (("vol", ~surf), ("surf", surf)):
        if mask.sum() == 0:
            continue
        mse = ((pred_n[mask] - y_n[mask]) ** 2).mean(0)
        for name, v in zip(FIELD_NAMES, mse.tolist()):
            out[f"mse_{region}_{name}"] = v
    return out


def _panel_lengths(xy: np.ndarray) -> np.ndarray:
    """Order surface nodes around the centroid and give each half of its two neighbour gaps."""
    c = xy.mean(0)
    order = np.argsort(np.arctan2(xy[:, 1] - c[1], xy[:, 0] - c[0]))
    s = xy[order]
    gaps = np.linalg.norm(np.roll(s, -1, 0) - s, axis=1)
    ds_sorted = 0.5 * (gaps + np.roll(gaps, 1))
    ds = np.empty_like(ds_sorted)
    ds[order] = ds_sorted
    return ds


def pressure_force_coeffs(xy, normals, p, u_inf, chord: float = 1.0) -> tuple[float, float]:
    """(CL, CD) from surface pressure, for shapes that are star-shaped about their centroid only. xy, normals: (S, 2); p: (S,); u_inf: (2,) freestream.

    Assumes normals point out of the body into the fluid, so the force on the body is -p n ds.
    """
    xy, normals, p, u_inf = (np.asarray(a, dtype=np.float64) for a in (xy, normals, p, u_inf))
    ds = _panel_lengths(xy)
    force = -(p[:, None] * normals * ds[:, None]).sum(0)
    U = np.linalg.norm(u_inf)
    drag_dir = u_inf / U
    lift_dir = np.array([-drag_dir[1], drag_dir[0]])
    q = 0.5 * U**2 * chord  # AirfRANS pressure is kinematic (p / rho)
    return float(force @ lift_dir / q), float(force @ drag_dir / q)


def coeffs_from_weights(w: np.ndarray, p: np.ndarray, u_inf: np.ndarray) -> tuple[float, float]:
    """Pressure-only (CL, CD). w: (S, 2) from data.force_weights; p: (S,) kinematic pressure."""
    w, p, u_inf = (np.asarray(a, dtype=np.float64) for a in (w, p, u_inf))
    force = (w * p[:, None]).sum(0)
    U = np.linalg.norm(u_inf)
    d = u_inf / U
    return float((force[1] * d[0] - force[0] * d[1]) / (0.5 * U**2)), float(force @ d / (0.5 * U**2))


def coeffs_from_sample(raw_x: np.ndarray, p: np.ndarray, surf: np.ndarray) -> tuple[float, float]:
    """raw_x is the UN-normalised input array (N, 7); p the un-normalised pressure (N,).

    AirfRANS normals point INTO the airfoil, hence the minus sign.
    """
    return pressure_force_coeffs(raw_x[surf, 0:2], -raw_x[surf, 5:7], p[surf], raw_x[0, 2:4])


def relative_error(pred: float, true: float, eps: float = 1e-6) -> float:
    return abs(pred - true) / (abs(true) + eps)


def spearman(a, b) -> float:
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])
