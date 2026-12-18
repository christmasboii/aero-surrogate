# AeroSurrogate

**Transformer and graph neural network surrogates for RANS airflow, with uncertainty and a solver-in-the-loop fallback, benchmarked on AirfRANS.**

Given an airfoil shape, Reynolds number and angle of attack, AeroSurrogate predicts the full velocity, pressure and turbulent-viscosity field on the ~200k-node OpenFOAM mesh in well under a second, plus lift and drag coefficients.

> Status: week 0 scaffold. Results table below fills in as runs finish.

## Results (AirfRANS `full` task)

| Model | Params | Vol. MSE p | Surf. MSE p | CL rel. err (median) | CL Spearman | Inference |
| --- | --- | --- | --- | --- | --- | --- |
| MLP (1 seed, 200 epochs) | 0.27M | 0.185 | 0.433 | 6.1% | 0.997 | 46 ms |
| PointNet | | | | | | |
| GraphSAGE (kNN) | | | | | | |
| Transolver | | | | | | |
| OpenFOAM (reference) | – | 0 | 0 | 0 | 1 | minutes |

MSEs are on normalised fields. CL is the pressure part only. Inference is the median per airfoil on the full mesh, on an RTX 4060 Laptop GPU.

## Quickstart (Windows, RTX 4060 8 GB)

```bash
# 1. Environment (Python 3.11 recommended)
python -m venv .venv && .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -e ".[data,track,dev]"

# 2. Check the install on synthetic data (CPU, ~10 s)
pytest -q

# 3. Get AirfRANS (several GB, once)
python scripts/download_airfrans.py --root data   # resumable; rerun if interrupted

# 4. Train
python -m aerosurrogate.train --config configs/mlp.yaml
python -m aerosurrogate.train --config configs/transolver.yaml --seed 0

# 5. Evaluate a checkpoint
python -m aerosurrogate.evaluate --ckpt runs/transolver_full_s0/model.pt --root data/Dataset --task full
```

The first training run converts the simulations to a float32 cache in `data/Dataset/npy_cache` (about 9 GB) and memory-maps it, because the official loader needs more than 16 GB of RAM for the `full` task.

## Layout

```
src/aerosurrogate/
  data.py        AirfRANS loading, normalisation, surface-preserving subsampling, synthetic data
  models/        mlp, pointnet, kNN GraphSAGE, Transolver (physics attention)
  train.py       one entry point, YAML configs, bf16 autocast, OneCycle, optional W&B
  evaluate.py    field MSEs, CL/CD errors, Spearman rank, inference time
  metrics.py     pressure-force integration, metric helpers
configs/         smoke (synthetic), mlp, graphsage, transolver
tests/           forward/backward for every model, physics sanity checks, training smoke test
```

## Roadmap

- [x] Week 0: scaffold, all models run, tests pass
- [ ] Week 1: real data, MLP baseline, eval harness matches the paper's MLP numbers
- [ ] Week 2: GraphSAGE / PointNet / MeshGraphNet-style GNN on mesh edges, W&B
- [ ] Week 3: Transolver on all four tasks, 3 seeds, continuity-loss ablation, OOD report
- [ ] Week 4: 5-model ensemble uncertainty + calibration; own OpenFOAM cases; solver-in-the-loop fallback
- [ ] Week 5: gradient-based shape optimisation verified in OpenFOAM; Gradio demo on Hugging Face Spaces

## Notes on the metrics

`metrics.py` integrates surface **pressure** only, which gives lift and the pressure part of drag. The official AirfRANS coefficients add wall shear stress; use `airfrans.Simulation(...).force_coefficient()` for numbers you report against the paper.

## Citation

Bonnet et al., *AirfRANS: High Fidelity Computational Fluid Dynamics Dataset for Approximating Reynolds-Averaged Navier–Stokes Solutions*, NeurIPS 2022 Datasets and Benchmarks. Wu et al., *Transolver: A Fast Transformer Solver for PDEs on General Geometries*, ICML 2024.
