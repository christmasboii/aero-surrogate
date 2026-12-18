import numpy as np
import torch

from aerosurrogate.data import Normalizer, SimDataset, make_synthetic
from aerosurrogate.metrics import coeffs_from_sample, pressure_force_coeffs, spearman
from aerosurrogate.models import REGISTRY, build_model
from aerosurrogate.train import main as train_main


def test_every_model_forward_and_backward():
    sims = make_synthetic(2, 600)
    ds = SimDataset(sims, Normalizer.fit(sims), n_points=400)
    b = ds[0]
    for name in REGISTRY:
        kw = {"dim": 32, "depth": 2} | ({"heads": 4, "slices": 8} if name == "transolver" else {})
        m = build_model(name, **kw)
        out = m(b)
        assert out.shape == b["y"].shape, name
        out.pow(2).mean().backward()


def test_subsampling_keeps_all_surface_nodes():
    sims = make_synthetic(1, 1000)
    ds = SimDataset(sims, Normalizer.fit(sims), n_points=300)
    assert ds[0]["surf"].sum().item() == 200
    assert len(ds[0]["x"]) == 300


def test_cylinder_has_no_pressure_lift_or_drag():
    # Potential flow around a cylinder: d'Alembert's paradox, CL = CD = 0.
    th = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    xy = np.stack([np.cos(th), np.sin(th)], 1)
    p = 0.5 * (1 - 4 * np.sin(th) ** 2)
    cl, cd = pressure_force_coeffs(xy, xy, p, np.array([1.0, 0.0]))
    assert abs(cl) < 1e-6 and abs(cd) < 1e-6


def test_flat_plate_lift_sign():
    # Lower pressure on top than bottom must give positive lift.
    th = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    xy = np.stack([np.cos(th), np.sin(th)], 1)
    p = -np.sign(xy[:, 1])
    cl, _ = pressure_force_coeffs(xy, xy, p, np.array([1.0, 0.0]))
    assert cl > 0


def test_sample_coeffs_use_dataset_normal_convention():
    # Dataset normals point into the body; suction on top must still give positive lift.
    s = make_synthetic(1, 600)[0]
    surf = s[:, 11] > 0.5
    cl, _ = coeffs_from_sample(s[:, :7], -np.sign(s[:, 1]), surf)
    assert cl > 0


def test_normalizer_matches_concatenated_stats():
    sims = make_synthetic(3, 700) + make_synthetic(1, 400, seed=5)
    norm, a = Normalizer.fit(sims), np.concatenate(sims).astype(np.float64)
    np.testing.assert_allclose(norm.x_mean, a[:, :7].mean(0), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(norm.y_std, a[:, 7:11].std(0), rtol=1e-5, atol=1e-6)


def test_spearman():
    assert spearman([1, 2, 3], [10, 20, 30]) == 1.0


def test_training_smoke(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(open("configs/smoke.yaml").read().replace("out_dir: runs", f"out_dir: {tmp_path}"))
    scores = train_main(["--config", str(cfg)])
    assert np.isfinite(scores["mse_vol_p"])
