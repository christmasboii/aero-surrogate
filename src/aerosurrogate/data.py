"""Data loading for AirfRANS plus a tiny synthetic stand-in for smoke tests.

AirfRANS per-simulation array layout (from `airfrans.dataset.load`), shape (N, 12):
    0-1  node position x, y
    2-3  inlet velocity components (encode Reynolds number and angle of attack)
    4    signed distance to the airfoil
    5-6  airfoil normals, pointing into the airfoil (zero away from the surface)
    7-10 targets: u, v, p, nut (turbulent viscosity)
    11   surface flag (1 on the airfoil wall)
Checked against airfrans.dataset.load on real simulations.
"""
from __future__ import annotations

import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import queue
import threading

import numpy as np
import torch
from torch.utils.data import Dataset

IN_COLS = slice(0, 7)
OUT_COLS = slice(7, 11)
SURF_COL = 11
FIELD_NAMES = ("u", "v", "p", "nut")


@dataclass
class Normalizer:
    """Per-channel mean/std computed on the training set only."""

    x_mean: torch.Tensor
    x_std: torch.Tensor
    y_mean: torch.Tensor
    y_std: torch.Tensor

    @classmethod
    def fit(cls, sims: list[np.ndarray]) -> "Normalizer":
        # One simulation at a time: the full training set does not fit in 16 GB of RAM.
        n = sum(len(s) for s in sims)
        mean = sum(np.asarray(s[:, :SURF_COL], dtype=np.float64).sum(0) for s in sims) / n
        var = sum(((np.asarray(s[:, :SURF_COL], dtype=np.float64) - mean) ** 2).sum(0) for s in sims) / n
        std = np.sqrt(var) + 1e-8
        f = lambda a: torch.tensor(a, dtype=torch.float32)
        return cls(f(mean[IN_COLS]), f(std[IN_COLS]), f(mean[OUT_COLS]), f(std[OUT_COLS]))

    def x(self, x):
        return (x - self.x_mean.to(x.device)) / self.x_std.to(x.device)

    def y(self, y):
        return (y - self.y_mean.to(y.device)) / self.y_std.to(y.device)

    def y_inv(self, y):
        return y * self.y_std.to(y.device) + self.y_mean.to(y.device)

    def state_dict(self):
        return {k: getattr(self, k) for k in ("x_mean", "x_std", "y_mean", "y_std")}

    @classmethod
    def from_state_dict(cls, d):
        return cls(**d)


class SimDataset(Dataset):
    """One item = one airfoil simulation, optionally subsampled to `n_points` nodes.

    Surface nodes are always kept (lift and drag live there); the rest is sampled at random.
    """

    def __init__(self, sims: list[np.ndarray], norm: Normalizer, n_points: int | None = None,
                 names: list[str] | None = None, weights: list[np.ndarray] | None = None):
        self.sims, self.norm, self.n_points = sims, norm, n_points
        self.weights = weights  # surface force weights, used for CL/CD in evaluate()
        self.names = names or [f"sim_{i}" for i in range(len(sims))]

    def __len__(self):
        return len(self.sims)

    def __getitem__(self, i):
        s = self.sims[i]
        if isinstance(s, np.memmap):  # a plain read: mapped pages pile up in RAM and thrash when it is short
            s = np.load(s.filename)
        surf = s[:, SURF_COL] > 0.5
        if self.n_points is not None and len(s) > self.n_points:
            surf_idx = np.flatnonzero(surf)
            vol_idx = np.flatnonzero(~surf)
            k = max(self.n_points - len(surf_idx), 0)
            vol_pick = np.random.choice(vol_idx, size=min(k, len(vol_idx)), replace=False)
            idx = np.concatenate([surf_idx, vol_pick])
            s, surf = s[idx], surf[idx]
        x = torch.tensor(s[:, IN_COLS], dtype=torch.float32)
        y = torch.tensor(s[:, OUT_COLS], dtype=torch.float32)
        # Surface nodes keep their dataset order in both branches above, so weights line up with them.
        extra = {} if self.weights is None else {"fw": torch.tensor(self.weights[i], dtype=torch.float32)}
        return extra | {
            "x": self.norm.x(x),
            "y": self.norm.y(y),
            "pos": x[:, :2],
            "raw_x": x,
            "surf": torch.tensor(surf),
            "name": self.names[i],
        }


def prefetch(loader, depth: int = 2):
    """Iterate over loader in a background thread, so that disk reads overlap with the GPU work."""
    q, end, stop = queue.Queue(depth), object(), threading.Event()

    def put(item):
        while not stop.is_set():
            try:
                return q.put(item, timeout=0.5)
            except queue.Full:
                pass

    def work():
        try:
            for b in loader:
                put(b)
                if stop.is_set():
                    return
            put(end)
        except BaseException as e:  # hand errors to the training loop
            put(e)

    threading.Thread(target=work, daemon=True).start()
    try:
        while (b := q.get()) is not end:
            if isinstance(b, BaseException):
                raise b
            yield b
    finally:
        stop.set()


def collate_single(batch):
    """Meshes have different sizes, so train with batch size 1 (standard for AirfRANS)."""
    assert len(batch) == 1, "use batch_size=1; accumulate gradients if you want bigger batches"
    return batch[0]


def _cache_one(root: str, name: str, out: str) -> None:
    """Convert one simulation to float32 .npy, with the columns `airfrans.dataset.load` returns."""
    import airfrans as af

    s = af.Simulation(root=root, name=name)
    arr = np.concatenate([s.position, s.input_velocity, s.sdf, s.normals, s.velocity, s.pressure,
                          s.nu_t, s.surface.reshape(-1, 1)], axis=-1).astype(np.float32)
    tmp = f"{out}.{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, out)


def load_airfrans(root: str, task: str = "full", train: bool = True, workers: int = 4):
    """Same data and split as `airfrans.dataset.load`, memory-mapped from a float32 cache.

    The official loader returns every simulation at once in float64 (about 14 GB for the `full`
    training split). The cache in `<root>/npy_cache` is built on first use.
    """
    key = ("full" if task == "scarce" and not train else task) + ("_train" if train else "_test")
    names = json.loads((Path(root) / "manifest.json").read_text())[key]
    cache = Path(root) / "npy_cache"
    cache.mkdir(exist_ok=True)
    paths = [cache / f"{n}.npy" for n in names]
    todo = [(n, p) for n, p in zip(names, paths) if not p.exists()]
    if todo:
        print(f"caching {len(todo)} simulations ({key}) in {cache}", flush=True)
        with ProcessPoolExecutor(min(workers, len(todo))) as ex:
            jobs = [ex.submit(_cache_one, str(root), n, str(p)) for n, p in todo]
            for job in jobs:
                job.result()
    return [np.load(p, mmap_mode="r") for p in paths], names


def force_weights(sim) -> np.ndarray:
    """(S, 2) weights w such that (w * p[:, None]).sum(0) is the pressure force / rho on the airfoil.

    p is the pressure on the surface nodes in dataset order. Built from the airfoil mesh, so it
    reproduces the pressure part of `airfrans.Simulation.force()`.
    """
    from airfrans.reorganize import reorganize

    n_surf = int(sim.surface.sum())
    node = reorganize(sim.position[sim.surface], sim.airfoil_position, np.arange(n_surf)[:, None])
    node = np.asarray(node).astype(int).ravel()
    ends = node[np.asarray(sim.airfoil.lines).reshape(-1, 3)[:, 1:]]
    cells = sim.airfoil.ptc(pass_point_data=False).cell_data
    nl = np.asarray(cells["Normals"])[:, :2].astype(np.float64) * np.asarray(cells["Length"])[:, None]
    w = np.zeros((n_surf, 2))
    for k in (0, 1):
        np.add.at(w, ends[:, k], 0.5 * nl)
    return w


def _cache_force_weights(root: str, name: str, out: str) -> None:
    import airfrans as af

    tmp = f"{out}.{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        np.save(f, force_weights(af.Simulation(root=root, name=name)))
    os.replace(tmp, out)


def load_force_weights(root: str, names: list[str], workers: int = 4) -> list[np.ndarray]:
    """Force weights per simulation, cached next to the fields."""
    folder = Path(root) / "npy_cache" / "force_weights"
    folder.mkdir(parents=True, exist_ok=True)
    todo = [n for n in names if not (folder / f"{n}.npy").exists()]
    if todo:
        print(f"caching force weights for {len(todo)} simulations", flush=True)
        with ProcessPoolExecutor(min(workers, len(todo))) as ex:
            for job in [ex.submit(_cache_force_weights, str(root), n, str(folder / f"{n}.npy")) for n in todo]:
                job.result()
    return [np.load(folder / f"{n}.npy") for n in names]


def make_synthetic(n_sims: int = 8, n_nodes: int = 2000, seed: int = 0):
    """Fake airfoil-like samples with the same column layout, for tests and CI only.

    A circle stands in for the airfoil; the "flow" is potential flow around a cylinder,
    so the targets are smooth and learnable. Not physics you should report.
    """
    rng = np.random.default_rng(seed)
    sims = []
    for _ in range(n_sims):
        U = rng.uniform(20, 80)
        aoa = math.radians(rng.uniform(-5, 15))
        R = 0.5
        n_surf = 200
        th = np.linspace(0, 2 * np.pi, n_surf, endpoint=False)
        surf_xy = np.stack([R * np.cos(th), R * np.sin(th)], 1)
        r = R + rng.exponential(0.8, n_nodes - n_surf)
        t = rng.uniform(0, 2 * np.pi, n_nodes - n_surf)
        vol_xy = np.stack([r * np.cos(t), r * np.sin(t)], 1)
        xy = np.concatenate([surf_xy, vol_xy])
        rr = np.linalg.norm(xy, axis=1)
        tt = np.arctan2(xy[:, 1], xy[:, 0]) - aoa
        ur = U * (1 - R**2 / rr**2) * np.cos(tt)
        ut = -U * (1 + R**2 / rr**2) * np.sin(tt)
        ang = tt + aoa
        u = ur * np.cos(ang) - ut * np.sin(ang)
        v = ur * np.sin(ang) + ut * np.cos(ang)
        p = 0.5 * (U**2 - (u**2 + v**2))
        nut = 1e-4 * np.exp(-(rr - R)) * U
        normals = np.zeros_like(xy)
        normals[:n_surf] = -surf_xy / R  # inward, as in AirfRANS
        surf = np.zeros(n_nodes)
        surf[:n_surf] = 1
        arr = np.column_stack([
            xy, np.full(n_nodes, U * math.cos(aoa)), np.full(n_nodes, U * math.sin(aoa)),
            rr - R, normals, u, v, p, nut, surf,
        ]).astype(np.float32)
        sims.append(arr)
    return sims
