"""Distance-aware conformal intervals for unseen speeds.

    python scripts/distance_conformal.py --fit runs/pood_uncertainty_base.npz --test runs/uncertainty_reynolds.npz

The ensemble's spread is too small at speeds it never saw. Here the interval half-width is
    q * spread * (1 + gamma * d),
where d is how far the inlet speed lies outside the speeds the members were trained on (in log speed,
as a fraction of the training range; 0 inside it). gamma and q are fitted on the `--fit` file only:
the ensemble trained on the middle half of the training speeds and scored on the outer quarters.
The test file is scored once, with gamma = 0 (plain conformal) and with the fitted gamma.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

COEFS = ("cl", "cd", "cdp", "cdv")
GAMMAS = np.concatenate([np.linspace(0, 2, 21), np.linspace(2.5, 20, 36)])


def speed(name) -> float:
    return float(str(name).split("_")[2])


def distance(names, lo, hi) -> np.ndarray:
    """Log-speed distance outside [lo, hi], as a fraction of log(hi / lo)."""
    s = np.log([speed(n) for n in names])
    a, b = np.log(lo), np.log(hi)
    return np.maximum(np.maximum(a - s, s - b), 0.0) / (b - a)


def conformal_q(score, level=0.9) -> float:
    s = np.sort(score)
    return float(s[min(int(np.ceil((len(s) + 1) * level)), len(s)) - 1])


def fit(err, std, d, level=0.9):
    """gamma with the narrowest median interval, q its split-conformal quantile."""
    best = None
    for g in GAMMAS:
        w = std * (1 + g * d)
        q = conformal_q(err / w, level)
        width = float(np.median(q * w))
        if best is None or width < best[2] - 1e-15:
            best = (float(g), q, width)
    return best[0], best[1]


def ensemble(npz):
    d = np.load(npz)
    ref, mem = d["coef"][:, 0], d["coef"][:, 1:]
    return d["names"], np.abs(mem.mean(1) - ref), np.maximum(mem.std(1, ddof=1), 1e-12), np.abs(ref)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", required=True, help="ensemble scored on the outer training speeds")
    ap.add_argument("--fit-range", nargs=2, type=float, required=True, help="speeds the --fit members trained on")
    ap.add_argument("--test", required=True)
    ap.add_argument("--test-range", nargs=2, type=float, default=(46.8, 77.9), help="speeds the --test members trained on")
    ap.add_argument("--out", default="runs/distance_conformal.json")
    args = ap.parse_args(argv)

    fn, fe, fs, _ = ensemble(args.fit)
    tn, te, ts, tref = ensemble(args.test)
    fd, td = distance(fn, *args.fit_range), distance(tn, *args.test_range)
    slow = np.array([speed(n) for n in tn]) < args.test_range[0]
    out = {"fit": args.fit, "test": args.test, "fit_airfoils": len(fn), "test_airfoils": len(tn),
           "fit_distance_max": float(fd.max()), "test_distance_max": float(td.max())}
    for j, k in enumerate(COEFS):
        g, q = fit(fe[:, j], fs[:, j], fd)
        q0 = conformal_q(fe[:, j] / fs[:, j])
        row = {"gamma": g, "q": q, "q_plain": q0}
        for tag, w in (("raw_normal", 1.645 * ts[:, j]), ("plain_conformal", q0 * ts[:, j]),
                       ("distance_aware", q * ts[:, j] * (1 + g * td))):
            hit = te[:, j] <= w
            row[tag] = {"coverage": float(hit.mean()), "coverage_slow": float(hit[slow].mean()),
                        "coverage_fast": float(hit[~slow].mean()),
                        "half_width_rel_median": float(np.median(w / tref[:, j]))}
        out[k] = row
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
