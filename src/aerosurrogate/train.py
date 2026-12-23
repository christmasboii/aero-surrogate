"""Train a surrogate.

    python -m aerosurrogate.train --config configs/transolver.yaml
    python -m aerosurrogate.train --config configs/smoke.yaml      # synthetic data, CPU, seconds
    python -m aerosurrogate.train --config configs/transolver.yaml --resume   # after an interruption

Loss = volume MSE + surface_weight * surface MSE (+ optional continuity penalty), all on
normalised targets. Batch size is 1 airfoil; use grad_accum for an effective bigger batch.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from .data import Normalizer, SimDataset, collate_single, load_airfrans, load_force_weights, make_synthetic, prefetch
from .evaluate import evaluate, official_coefficients
from .models import build_model


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_data(cfg):
    d = cfg["data"]
    if d["source"] == "synthetic":
        train = make_synthetic(d.get("n_train", 16), d.get("n_nodes", 2000), seed=0)
        test = make_synthetic(d.get("n_test", 4), d.get("n_nodes", 2000), seed=1)
        return train, None, test, None
    train, tr_names = load_airfrans(d["root"], d["task"], train=True)
    if d.get("speed_edges"):  # pseudo out-of-distribution: train on middle speeds, score on the outer ones
        lo, hi = speed_edge_split(tr_names, d["speed_edges"])
        mid = [i for i in range(len(train)) if i not in set(lo) | set(hi)]
        val = lo + hi
        return [train[i] for i in mid], [tr_names[i] for i in mid], [train[i] for i in val], [tr_names[i] for i in val]
    if d.get("n_val"):  # ablations: score on held-out TRAINING airfoils, never on the test set
        k, n = d["n_val"], d.get("n_train", len(train) - d["n_val"])
        return train[k:k + n], tr_names[k:k + n], train[:k], tr_names[:k]
    test, te_names = load_airfrans(d["root"], d["task"], train=False)
    return train, tr_names, test, te_names


def speed_of(name: str) -> float:
    """Inlet speed in m/s from an AirfRANS simulation name (airFoil2D_SST_<U>_<aoa>_...)."""
    return float(name.split("_")[2])


def speed_edge_split(names, frac):
    """Indices of the slowest and fastest `frac` of the simulations, by inlet speed."""
    order = sorted(range(len(names)), key=lambda i: speed_of(names[i]))
    k = int(round(frac * len(names)))
    return order[:k], order[-k:]


def force_loss(pred, b, p_std):
    """Error of pressure lift and drag, in units of 0.1 (CL) and 0.01 (CD).

    Quadratic when small and linear when large, so the gradient stays bounded. A plain square swamps
    the field loss: it improved the totals but ruined the pressure field (see the README ablation).
    """
    u = b["raw_x"][0, 2:4]
    U = u.norm()
    dp = (pred - b["y"])[b["surf"], 2:3] * p_std
    f = (b["fw"] * dp).sum(0) / (0.5 * U**2)
    d = u / U
    d_cl, d_cd = f[1] * d[0] - f[0] * d[1], f @ d
    return sum(2 * ((1 + (e / s) ** 2).sqrt() - 1) for e, s in ((d_cl, 0.1), (d_cd, 0.01)))


def point_drag_loss(pred, b, p_std):
    """Surface pressure error weighted by how much each node contributes to drag.

    Errors are squared node by node, so they cannot cancel the way they can in `force_loss`.
    """
    u = b["raw_x"][0, 2:4]
    w = (b["fw"] @ (u / u.norm())).abs()
    dp = (pred - b["y"])[b["surf"], 2] * p_std / (0.5 * (u**2).sum())
    return ((w / w.mean()) * dp**2).mean()


def continuity_penalty(model_out_raw, pos):
    """Placeholder hook for the physics ablation (week 3).

    Computing div(u) on scattered points needs neighbour-based finite differences or an
    autograd-friendly coordinate input. Implement with knn_graph + least squares gradients.
    """
    raise NotImplementedError("week 3: implement the continuity loss ablation")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--resume", action="store_true", help="continue from last.pt in the run folder, if any")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    # CPU threads for the batch preparation. Many idle-spinning threads slow the laptop down when the
    # processor is the bottleneck; set AERO_TORCH_THREADS or write a number into runs/TORCH_THREADS.
    knob = os.environ.get("AERO_TORCH_THREADS") or (Path("runs/TORCH_THREADS").read_text().strip()
                                                    if Path("runs/TORCH_THREADS").exists() else "")
    if knob:
        torch.set_num_threads(int(knob))
        print("torch threads", int(knob), flush=True)
    seed = args.seed if args.seed is not None else cfg.get("seed", 0)
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() and cfg.get("device", "auto") != "cpu" else "cpu")
    train_sims, tr_names, test_sims, te_names = load_data(cfg)
    norm = Normalizer.fit(train_sims)
    tcfg = cfg["train"]
    fl, pl = tcfg.get("force_weight", 0.0), tcfg.get("point_drag_weight", 0.0)
    tr_w = load_force_weights(cfg["data"]["root"], tr_names) if fl or pl else None
    train_ds = SimDataset(train_sims, norm, n_points=tcfg.get("n_points"), names=tr_names, weights=tr_w)
    weights = load_force_weights(cfg["data"]["root"], te_names) if te_names else None
    test_ds = SimDataset(test_sims, norm, n_points=None, names=te_names, weights=weights)
    loader = DataLoader(train_ds, batch_size=1, shuffle=True, collate_fn=collate_single,
                        num_workers=tcfg.get("num_workers", 0))

    model = build_model(cfg["model"]["name"], **cfg["model"].get("kwargs", {})).to(device)
    if hasattr(model, "set_stats"):
        model.set_stats(norm)
    if cfg.get("init_from"):  # fine-tuning: start from a trained model and keep its normalisation
        cfg["init_from"] = str(cfg["init_from"]).format(seed=seed)
        ck = torch.load(cfg["init_from"], map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        norm = Normalizer.from_state_dict(ck["norm"])
        train_ds.norm = test_ds.norm = norm
        print("initialised from", cfg["init_from"], flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model={cfg['model']['name']} params={n_params/1e6:.2f}M device={device}")

    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg.get("weight_decay", 1e-4))
    accum = tcfg.get("grad_accum", 1)
    steps = tcfg["epochs"] * len(loader) // accum
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tcfg["lr"], total_steps=max(steps, 1))
    use_amp = device.type == "cuda" and tcfg.get("amp", True)
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    sw = tcfg.get("surface_weight", 1.0)

    wandb_run = None
    if cfg.get("wandb", {}).get("enabled"):
        import wandb
        wandb_run = wandb.init(project=cfg["wandb"].get("project", "aero-surrogate"), config=cfg)

    run = cfg.get("run_name") or f"{cfg['model']['name']}_{cfg['data'].get('task', 'syn')}"
    out_dir = Path(cfg.get("out_dir", "runs")) / f"{run}_s{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    def save(obj, name):
        torch.save(obj, out_dir / f"{name}.tmp")
        os.replace(out_dir / f"{name}.tmp", out_dir / name)  # a crash mid-write keeps the old file

    def save_all(epoch):
        save({"model": model.state_dict(), "norm": norm.state_dict(), "cfg": cfg}, "model.pt")
        save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
              "scaler": scaler.state_dict(), "step": step, "epoch": epoch, "train_cfg": tcfg}, "last.pt")

    step, start, t0 = 0, 0, time.time()
    if args.resume and (out_dir / "last.pt").exists():
        ck = torch.load(out_dir / "last.pt", map_location=device, weights_only=False)
        if ck["train_cfg"] != tcfg:
            raise SystemExit("the train config changed since last.pt was saved; cannot resume its LR schedule")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        step, start = ck["step"], ck["epoch"] + 1
        set_seed(seed + start)  # fresh shuffles and subsamples, not a repeat of the first epochs
        print(f"resumed at epoch {start}", flush=True)
    for epoch in range(start, tcfg["epochs"]):
        model.train()
        running = 0.0
        for i, b in enumerate(prefetch(loader)):
            b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                pred = model(b)
            pred = pred.float()
            err = pred - b["y"]
            if hasattr(model, "error_weight"):
                err = err * model.error_weight(b)
            err = err ** 2
            surf = b["surf"]
            loss = err[~surf].mean() + (sw * err[surf].mean() if surf.any() else 0.0)
            if fl:
                loss = loss + fl * force_loss(pred, b, norm.y_std[2].item())
            if pl:
                loss = loss + pl * point_drag_loss(pred, b, norm.y_std[2].item())
            scaler.scale(loss / accum).backward()
            if (i + 1) % accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.get("clip", 1.0))
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                if step < steps:
                    sched.step()
                step += 1
            running += loss.item()
        msg = {"epoch": epoch, "train_loss": running / len(loader), "lr": opt.param_groups[0]["lr"],
               "elapsed_s": round(time.time() - t0, 1)}
        save_all(epoch)  # every epoch, and before the slow evaluation
        if (epoch + 1) % tcfg.get("eval_every", 10) == 0 or epoch == tcfg["epochs"] - 1:
            msg.update({f"test/{k}": v for k, v in evaluate(model, test_ds, norm, device, tcfg.get("n_points")).items()})
        print(json.dumps(msg), flush=True)
        if wandb_run:
            wandb_run.log(msg, step=epoch)

    final = evaluate(model, test_ds, norm, device, tcfg.get("n_points"))
    if tcfg.get("official"):
        final.update(official_coefficients(model, test_ds, norm, device, cfg["data"]["root"], tcfg.get("n_points")))
    (out_dir / "scores.json").write_text(json.dumps(final, indent=2))
    print("saved", out_dir)
    return final


if __name__ == "__main__":
    main()
