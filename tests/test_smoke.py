import numpy as np
import pytest
import torch

from aerosurrogate.data import Normalizer, SimDataset, force_weights, make_synthetic
from aerosurrogate.evaluate import predict
from aerosurrogate.metrics import coeffs_from_sample, coeffs_from_weights, pressure_force_coeffs, spearman
from aerosurrogate.models import REGISTRY, build_model
from aerosurrogate.train import force_loss, point_drag_loss, main as train_main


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


@pytest.mark.parametrize("dynamic,speed_free", [(False, False), (True, False), (True, True)])
def test_near_wall_wrapper(dynamic, speed_free):
    sims = make_synthetic(2, 600)
    norm = Normalizer.fit(sims)
    b = SimDataset(sims, norm)[0]
    for name in REGISTRY:
        kw = {"dim": 32, "depth": 2} | ({"heads": 4, "slices": 8} if name == "transolver" else {})
        m = build_model(name, near_wall={"dynamic": dynamic, "nut_dynamic": speed_free,
                                         "speed_free_inputs": speed_free}, **kw)
        m.set_stats(norm)
        out = m(b)
        vel = norm.y_inv(out)[b["surf"], :2]
        assert vel.abs().max() < 1e-3, name  # no slip by construction
        (((out - b["y"]) * m.error_weight(b)) ** 2).mean().backward()
        assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None), name


def test_speed_free_inputs_ignore_speed_except_log_feature():
    """Two flows that differ only in speed give identical inputs apart from the log-speed features."""
    from aerosurrogate.models import near_wall as nw

    sims = make_synthetic(1, 300)
    norm = Normalizer.fit(sims)
    b = SimDataset(sims, norm)[0]
    seen = []
    base = type("Spy", (torch.nn.Module,), {"forward": lambda self, bb: seen.append(bb["x"]) or bb["x"][:, :4]})()
    m = nw.NearWall(base, dynamic=True, nut_dynamic=True, speed_free_inputs=True)
    m.set_stats(norm)
    fast = dict(b, raw_x=b["raw_x"].clone())
    fast["raw_x"][:, 2:4] *= 1.5
    m(b), m(fast)
    diff = (seen[0] - seen[1]).abs().amax(0)
    assert diff[2] < 1e-5 and diff[3] > 0.1  # same angle, different log speed
    assert diff[-1] > 0.1 and diff[[0, 1, 4, 5, 6]].max() < 1e-6


def test_speed_edge_split():
    from aerosurrogate.train import speed_edge_split

    names = [f"airFoil2D_SST_{u}_1.0_2.0" for u in (50.0, 31.5, 80.2, 60.0, 47.0, 70.1, 65.0, 40.0)]
    lo, hi = speed_edge_split(names, 0.25)
    assert sorted(names[i].split("_")[2] for i in lo) == ["31.5", "40.0"]
    assert sorted(names[i].split("_")[2] for i in hi) == ["70.1", "80.2"]


def test_near_wall_weight_recovers_wall_slope():
    # u = slope * d close to the wall: a 10% slope error must give the same loss at 1 and 10 micrometres.
    m = build_model("mlp", near_wall={"dynamic": True}, dim=8, depth=1)
    raw = torch.zeros(2, 7)
    raw[:, 2], raw[:, 4] = 50.0, torch.tensor([1e-6, 1e-5])
    err = torch.zeros(2, 4)
    err[:, 0] = 0.1 * 1e5 * raw[:, 4]
    e = (err * m.error_weight({"raw_x": raw}))[:, 0]
    assert abs(e[0] / e[1] - 1) < 0.1 and e[0] > 0.03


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


def test_force_weights_on_thin_cambered_airfoil():
    # A thin, strongly cambered body: sorting points by angle around the centroid scrambles them,
    # weights from the mesh must not. Constant pressure gives no force; p = y gives the area.
    from types import SimpleNamespace

    pv = pytest.importorskip("pyvista")
    pytest.importorskip("airfrans")
    n = 400
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x = 0.5 + 0.5 * np.cos(th)
    xy = np.stack([x, 0.4 * x * (1 - x) + 0.01 * np.sin(th)], 1)
    lines = np.stack([np.full(n, 2), np.arange(n), np.roll(np.arange(n), -1)], 1)
    mesh = pv.PolyData(np.column_stack([xy, np.zeros(n)]), lines=lines.ravel())
    t = np.roll(xy, -1, 0) - np.roll(xy, 1, 0)
    inward = np.column_stack([-t[:, 1], t[:, 0], np.zeros(n)]) / np.linalg.norm(t, axis=1)[:, None]
    mesh.point_data["Normals"] = inward
    mesh = mesh.compute_cell_sizes(area=False, volume=False)
    perm = np.random.default_rng(0).permutation(n)  # dataset order differs from mesh order
    sim = SimpleNamespace(surface=np.ones(n, bool), position=xy[perm], airfoil_position=xy, airfoil=mesh)
    w = force_weights(sim)
    area = np.pi * 0.5 * 0.01
    cl, cd = coeffs_from_weights(w, np.ones(n), np.array([1.0, 0.0]))
    assert abs(cl) < 1e-3 and abs(cd) < 1e-3
    cl, _ = coeffs_from_weights(w, -xy[perm][:, 1], np.array([1.0, 0.0]))
    assert abs(cl / 2 - area) < 0.05 * area
    bad, _ = pressure_force_coeffs(xy[perm], -inward[perm, :2], -xy[perm][:, 1], np.array([1.0, 0.0]))
    assert abs(bad / 2 - area) > 0.5 * area  # the old method fails here


def test_force_loss_matches_coefficient_errors_after_subsampling():
    sims = make_synthetic(1, 900)
    s, norm = sims[0], Normalizer.fit(sims)
    surf = s[:, 11] > 0.5
    w = s[surf, 5:7] * (np.pi / surf.sum())  # normals point into the body
    b = SimDataset(sims, norm, n_points=400, weights=[w])[0]
    pred = b["y"].clone()
    assert force_loss(pred, b, norm.y_std[2].item()) == 0
    bump = 30.0 * b["pos"][b["surf"]].sum(1)
    pred[b["surf"], 2] += bump / norm.y_std[2]
    p = s[surf, 9]
    a, c = coeffs_from_weights(w, p, s[0, 2:4])
    a2, c2 = coeffs_from_weights(w, p + bump.numpy(), s[0, 2:4])
    want = sum(2 * (np.sqrt(1 + e**2) - 1) for e in ((a2 - a) / 0.1, (c2 - c) / 0.01))
    assert abs(force_loss(pred, b, norm.y_std[2].item()).item() / want - 1) < 1e-2


def test_naca_and_mesh_bending():
    from airfrans.naca_generator import camber_line, thickness_dist

    from aerosurrogate.design import MorphedMesh, naca4

    theta = torch.tensor([4.0, 4.0, 12.0], dtype=torch.float64)
    xc = torch.linspace(0, 1, 200, dtype=torch.float64)
    up, lo = naca4(xc, torch.ones(200), theta), naca4(xc, -torch.ones(200), theta)
    yc, dyc = camber_line([4.0, 4.0], xc.numpy())
    np.testing.assert_allclose((up + lo).numpy()[:, 1] / 2, yc, atol=1e-9)
    np.testing.assert_allclose((up - lo).norm(dim=1).numpy() / 2, thickness_dist(0.12, xc.numpy()), atol=1e-9)

    s = np.concatenate([up.numpy()[::-1], lo.numpy()[1:-1]])
    v = np.random.default_rng(0).uniform([-1, 0.3], [2, 1.5], (500, 2))
    arr = np.zeros((len(s) + 500, 12))
    arr[:, :2], arr[:, 2], arr[: len(s), 11] = np.concatenate([s, v]), 50.0, 1
    arr[len(s):, 4] = np.linalg.norm(v[:, None] - s[None], axis=2).min(1)
    mesh = MorphedMesh(arr, [4.0, 4.0, 12.0])
    assert mesh.fit_error < 5e-5  # half the spacing of the dense curve sampling
    th = theta.clone().requires_grad_(True)
    raw, surf = mesh.inputs(th, torch.arange(500))
    np.testing.assert_allclose(surf.detach().numpy(), mesh.surf0.numpy(), atol=1e-12)  # unchanged shape, unchanged mesh
    np.testing.assert_allclose(raw[len(s):, 4].detach().numpy(), arr[len(s):, 4], atol=2e-3)
    assert (raw[: len(s), 5:7] * (surf - surf.mean(0))).sum(1).mean() < 0  # normals point inward
    raw[:, :5].sum().backward()
    assert torch.isfinite(th.grad).all()

    before = mesh.vol0.clone()
    mesh.set_flow(60.0, 5.0)
    moved = mesh.vol0 - before
    assert (moved[before[:, 0] <= 1] == 0).all() and moved[before[:, 0] > 1.1, 1].max() > 0  # only the wake turns
    np.testing.assert_allclose(mesh.u_inf.norm().item(), 60.0)
    mesh.set_flow(50.0, 0.0)
    np.testing.assert_allclose(mesh.vol0.numpy(), before.numpy(), atol=1e-12)


def test_point_drag_loss_cannot_cancel():
    sims = make_synthetic(1, 900)
    s, norm = sims[0], Normalizer.fit(sims)
    b = SimDataset(sims, norm, weights=[s[s[:, 11] > 0.5, 5:7]])[0]
    pred = b["y"].clone()
    pred[b["surf"], 2] += 1.0  # constant offset: no net force, still wrong
    assert force_loss(pred, b, 1.0) < 1e-6 and point_drag_loss(pred, b, norm.y_std[2].item()) > 0


def test_normalizer_matches_concatenated_stats():
    sims = make_synthetic(3, 700) + make_synthetic(1, 400, seed=5)
    norm, a = Normalizer.fit(sims), np.concatenate(sims).astype(np.float64)
    np.testing.assert_allclose(norm.x_mean, a[:, :7].mean(0), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(norm.y_std, a[:, 7:11].std(0), rtol=1e-5, atol=1e-6)


def test_predict_covers_every_node_at_training_density():
    sims = make_synthetic(1, 1500)
    b = SimDataset(sims, Normalizer.fit(sims))[0]
    sizes = []

    def model(d):  # returns its input, so every node must get its own row back
        sizes.append((len(d["x"]), int(d["surf"].sum())))
        return d["x"][:, :4]

    out = predict(model, b, n_points=500)
    assert torch.allclose(out, b["x"][:, :4])
    assert len(sizes) == 5 and all(s == (500, 200) for s in sizes)


def test_spearman():
    assert spearman([1, 2, 3], [10, 20, 30]) == 1.0


def test_training_smoke(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(open("configs/smoke.yaml").read().replace("out_dir: runs", f"out_dir: {tmp_path}"))
    scores = train_main(["--config", str(cfg)])
    assert np.isfinite(scores["mse_vol_p"])


def test_finetune_starts_from_the_given_model(tmp_path):
    text = open("configs/smoke.yaml").read().replace("out_dir: runs", f"out_dir: {tmp_path.as_posix()}")
    cfg = tmp_path / "c.yaml"
    cfg.write_text(text)
    train_main(["--config", str(cfg)])
    first = next(tmp_path.glob("*/model.pt"))
    cfg.write_text(text.replace("lr: 1.0e-3", "lr: 0.0") + f"run_name: ft\ninit_from: {first.as_posix()}\n")
    train_main(["--config", str(cfg)])
    a = torch.load(first, weights_only=False)
    b = torch.load(tmp_path / "ft_s0" / "model.pt", weights_only=False)
    assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
    assert all(torch.equal(a["norm"][k], b["norm"][k]) for k in a["norm"])


def test_resume_continues_from_last_checkpoint(tmp_path, monkeypatch):
    import aerosurrogate.train as T

    text = open("configs/smoke.yaml").read().replace("out_dir: runs", f"out_dir: {tmp_path}")
    cfg = tmp_path / "c.yaml"
    cfg.write_text(text.replace("eval_every: 3", "eval_every: 1"))
    real, calls = T.evaluate, []

    def dies_in_second_epoch(*a):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(*a)

    monkeypatch.setattr(T, "evaluate", dies_in_second_epoch)
    try:
        train_main(["--config", str(cfg)])
    except KeyboardInterrupt:
        pass
    last = next(tmp_path.glob("*/last.pt"))
    before = torch.load(last, weights_only=False)
    assert before["epoch"] == 1
    monkeypatch.setattr(T, "evaluate", real)
    train_main(["--config", str(cfg), "--resume"])
    after = torch.load(last, weights_only=False)
    assert after["epoch"] == 2 and after["step"] == before["step"] + 8  # exactly one more epoch


def test_prefetch_keeps_order_and_errors():
    from aerosurrogate.data import prefetch
    assert list(prefetch(range(20))) == list(range(20))

    def broken():
        yield 1
        raise ValueError("bad file")

    it = prefetch(broken())
    assert next(it) == 1
    with pytest.raises(ValueError):
        next(it)


def test_uncertainty_calibration():
    from aerosurrogate.uncertainty import report, summarise
    rng = np.random.default_rng(0)
    true_std = rng.uniform(0.1, 3, 4000)
    err = rng.normal(0, true_std)
    good, useless = summarise(err, true_std / 2), summarise(err, rng.permutation(true_std))
    assert good["spearman"] > 0.4 > 0.1 > abs(useless["spearman"])
    assert good["error_kept80"] < 0.9 < useless["error_kept80"]
    assert good["coverage90_raw"] < 0.75  # half the true spread is overconfident
    assert abs(good["coverage90_calibrated"] - 0.9) < 0.02
    coef = rng.normal(1, 0.1, (30, 4, 4))
    r = report({"coef": coef, "field_p": rng.random((30, 50, 2))})
    assert r["members"] == 3 and r["airfoils"] == 30
