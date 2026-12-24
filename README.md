# AeroSurrogate

**A Transolver (physics-attention transformer) surrogate for RANS airflow around airfoils, with ensemble uncertainty and an OpenFOAM-checked design loop, benchmarked on AirfRANS against an MLP baseline.**

Given an airfoil shape, Reynolds number and angle of attack, AeroSurrogate predicts the full velocity, pressure and turbulent-viscosity field on the ~200k-node OpenFOAM mesh in well under a second, plus lift and drag coefficients.

> Status: MLP and Transolver (one seed each) and the near-wall Transolver (three seeds) are trained on the `full` task. On unseen speeds, the near-wall Transolver has three seeds in an earlier and a speed-independent version, and the MLP one seed; on unseen angles, the near-wall Transolver and the MLP have one seed each. PointNet and kNN GraphSAGE models are implemented and unit-tested but not trained or benchmarked.

## Results (AirfRANS `full` task, 200 test airfoils)

| Model | Params | Vol. MSE p | Surf. MSE p | CL rel. err (median) | CL Spearman | Inference |
| --- | --- | --- | --- | --- | --- | --- |
| MLP (1 seed, 200 epochs) | 0.27M | 0.185 | 0.433 | 5.4% | 0.996 | 45 ms |
| Transolver (1 seed, 140 epochs) | 3.93M | 0.0016 | 0.0034 | 1.0% | 0.9995 | 495 ms |
| Transolver + near-wall (3 seeds, 140 epochs) | 3.93M | 0.0007 ± 0.0001 | 0.0016 ± 0.0003 | 0.9% ± 0.04 | 0.9996 | 496 ms |
| **+ drag fine-tuning** (3 seeds, 8 more epochs) | 3.93M | 0.0007 ± 0.0001 | 0.0016 ± 0.0002 | 0.7% ± 0.04 | 0.9997 | 497 ms |
| OpenFOAM (reference) | – | 0 | 0 | 0 | 1 | 23 min (authors, 16 processes) |

MSEs are on normalised fields. CL is the pressure part only. Inference is the median per airfoil on the full mesh, on an RTX 4060 Laptop GPU.

**Speedup.** One original AirfRANS case (20,000 simpleFoam iterations, 279k cells) took the dataset authors 1,354 s on 16 processes, about 2,700 times the Transolver's 0.50 s. On this laptop (8 processes, OpenFOAM 2412 in WSL) 400 iterations scale to about 2.8 hours. Five other cases in the authors' logs took 21 to 53 minutes. The iteration count is fixed, so a run stopped at convergence could be shorter.

**Lift and drag**, median relative error against the official airfrans routine:

| Model | Total lift | Total drag | Skin friction | Pressure drag | Total drag Spearman |
| --- | --- | --- | --- | --- | --- |
| MLP | 5.5% | 1,804% | 2,689% | 154% | 0.09 |
| Transolver | 1.2% | 1,255% | 1,950% | 40% | 0.14 |
| Transolver + near-wall (3 seeds) | 0.88% ± 0.03 | 11.1% ± 1.8 | 1.2% ± 0.2 | 33% ± 6 | 0.77 ± 0.02 |
| **+ drag fine-tuning** (3 seeds) | 0.72% ± 0.04 | 7.6% ± 1.9 | 1.1% ± 0.3 | 23% ± 5 | 0.85 ± 0.02 |
| **Average of the 3 fine-tuned models** | **0.51%** | **6.2%** | 1.1% | **18%** | **0.88** |

± is the standard deviation between seeds.

The near-wall model (`models/near_wall.py`) gives the network distance features down to 10 micrometres, makes velocity zero on the wall by construction, and trains on the wall slope. Pressure drag is the remaining weak spot: it is a small remainder of large cancelling pressures (median coefficient 0.003).

The best model adds 8 epochs with surface pressure errors weighted by their drag contribution (`configs/transolver_nearwall_drag.yaml`). There is no full-size control run with 8 plain extra epochs, so part of the gain may come from the extra training itself.

**Inference density matters.** The Transolver trains on 32k points that always include the whole surface. One pass over the full mesh has a surface share about 5 times smaller, which biases it: median CL error 7.1%. `evaluate.predict` runs the mesh in groups at the training density instead, giving 1.0%. Compare with `evaluate.py --full-mesh`.

### What it looks like

![Typical test airfoil: pressure and speed from OpenFOAM, from the Transolver, and the difference](docs/figures/fields_typical.png)

![Surface pressure on the typical, best and worst test airfoil by lift error](docs/figures/cp_surface.png)

Cases are picked by relative lift error, so the worst one is an airfoil with almost no lift (-0.020, predicted -0.039). Field maps for the [best](docs/figures/fields_best.png) and [worst](docs/figures/fields_worst.png) case; regenerate with `python scripts/make_figures.py`. The figures show the near-wall model before drag fine-tuning.

### Does it know when it is wrong?

Three separately trained copies predict every test airfoil; where they disagree, the model should be less sure (`python -m aerosurrogate.uncertainty`).

| | Lift | Total drag | Pressure drag | Skin friction |
| --- | --- | --- | --- | --- |
| Rank correlation of spread with actual error | 0.35 | 0.48 | 0.49 | 0.23 |
| Mean error after dropping the 20% least certain airfoils | -23% | -39% | -40% | -9% |
| True value inside the raw 90% interval | 79% | 75% | 75% | 56% |
| Same, after calibration on the other half of the airfoils | 90% | 90% | 90% | 90% |

The spread is a useful warning for drag: the fifth of airfoils with the largest spread has a mean drag error about 4 times that of the rest. It is a weak guide for skin friction. The raw spread is overconfident, so intervals must be widened by calibration. For the pressure field, spread and error rank airfoils almost identically (0.97), but only roughly match point by point (0.51). The calibration halves both come from the test set; the next section repeats the test on unfamiliar speeds.

### Where it breaks: speeds it never saw

AirfRANS `reynolds` task: trained on 504 airfoils at 47 to 78 m/s, scored on 496 at 31 to 47 and 78 to 94 m/s. Median errors; ± is the standard deviation between seeds.

| | Total lift | Total drag | Pressure drag | Skin friction | Surf. MSE p | Total drag Spearman |
| --- | --- | --- | --- | --- | --- | --- |
| MLP (1 seed) | 9.9% | 1,743% | 366% | 2,612% | 1.05 | -0.14 |
| **Speed-independent inputs + near-wall + drag fine-tuning** (3 seeds) | **1.6% ± 0.3** | **17% ± 3** | **51% ± 8** | 2.6% ± 0.2 | **0.0048** | **0.65 ± 0.14** |
| Earlier near-wall + drag fine-tuning (3 seeds) | 1.7% ± 0.3 | 21% ± 4 | 58% ± 9 | **2.1% ± 0.1** | 0.0075 | 0.64 ± 0.14 |
| Average of the 3 speed-independent models | 1.4% | 14% | 45% | 2.6% | | 0.72 |
| Average of the 3 earlier models | 1.4% | 19% | 51% | 2.0% | | 0.69 |
| Earlier model on familiar speeds (`full` task, 3 seeds) | 0.7% | 7.6% | 23% | 1.1% | 0.0016 | 0.85 |

Lift and skin friction hold up; drag does not. The slowest air is hardest: for the average of the 3 earlier models, pressure drag error is 104% at 31 to 39 m/s, 40% at 39 to 47, 38% at 78 to 86 and 49% at 86 to 94 m/s. Part of the drop may come from training on 504 airfoils, not 800.

**Making the model speed-independent.** The earlier model already scaled velocity by the inlet speed U and pressure by U². Two more changes remove U everywhere else: turbulent viscosity is scaled by U as well, and the inlet-velocity inputs are replaced by the angle of attack and log(U / 60 m/s), so speed enters only as one smooth scalar. The change was chosen without the test set: trained on the middle half of the training speeds (55 to 70 m/s, 252 airfoils) and scored on the outer quarters (252), the speed-independent model (1 seed) beat all 3 seeds of the earlier one on pressure drag (78% against 81 to 115%) and drag ranking (0.61 against 0.50 to 0.56), with total drag at the low end (26% against 26 to 33%). Its skin friction was worse (3.1% against 1.8 to 2.8%). On the test set the gain is real but about the size of the seed-to-seed spread: total drag error 17% ± 3 against 21% ± 4 (single seeds 14.6%, 20.6% and 16.5%), pressure drag 51% against 58%, surface pressure error down by a third, skin friction worse (2.6% against 2.1%). The `full` model was not changed (see the validation check below).

**Does disagreement flag unfamiliar speeds?** Partly. The same test on the three `reynolds` models (`runs/uncertainty_reynolds.json`):

| | Lift | Total drag | Pressure drag | Skin friction |
| --- | --- | --- | --- | --- |
| Median spread, unfamiliar / familiar speeds | 1.6x | 1.8x | 1.9x | 1.6x |
| Median error, unfamiliar / familiar speeds | 2.8x | 3.0x | 2.8x | 1.9x |
| Spread separates unfamiliar from familiar airfoils (AUROC) | 0.64 | 0.74 | 0.72 | 0.68 |
| Rank correlation of spread with actual error | 0.23 | 0.39 | 0.38 | 0.10 |
| True value inside the raw 90% interval | 62% | 60% | 60% | 49% |

The spread grows away from the training speeds, and it tracks distance from the training range about as well as the error does (rank correlation 0.39 and 0.35 for drag). But it grows less than the error, so raw intervals are more overconfident than on familiar speeds (60% coverage against 75%). Calibrating on half of the unfamiliar airfoils restores 90%, but needs simulations at those speeds. Without them, calibrating only on training speeds is a partial fix: an ensemble trained on the middle half of the training speeds and calibrated on the outer quarters lifts test coverage from 49-62% to 76% (lift), 77% (drag), 79% (pressure drag) and 85% (skin friction), short of 90%. Widening the interval further with distance from the training speeds, fitted the same way, did not help (76%, 79%, 77%, 80%); `scripts/distance_conformal.py`, `runs/distance_conformal.json`. The familiar figures come from the `full` models, trained on 800 airfoils rather than 504.

### Where it breaks: angles it never saw

AirfRANS `aoa` task: trained on 804 airfoils at -2.5 to 12.5 degrees, scored on 196 below (111) or above (85) that range. One seed each; median errors.

| | Total lift | Total drag | Pressure drag | Skin friction | Surf. MSE p | Total drag Spearman |
| --- | --- | --- | --- | --- | --- | --- |
| MLP | 8.4% | 1,620% | 201% | 2,664% | 3.17 | 0.27 |
| Transolver + near-wall | 3.2% | 27% | 64% | 1.7% | 0.051 | 0.66 |
| **+ drag fine-tuning** | 3.8% | **25%** | **61%** | 1.8% | 0.051 | **0.72** |
| Same model on familiar angles (`full` task, 3 seeds) | 0.7% | 7.6% | 23% | 1.1% | 0.0016 | 0.85 |

New angles are harder than new speeds: surface pressure error is about 30 times the familiar value (5 times for speeds), and the turbulence field degrades most. Drag fine-tuning helps drag here but costs some lift.

### Airfoil design, checked in OpenFOAM

`python -m aerosurrogate.design --ckpt <model.pt>` changes the NACA camber, camber position and thickness by gradient ascent on lift-to-drag, with gradients through the Transolver and a bent mesh. Gradients match finite differences, and 60 steps take about 20 s.

Starting from a dataset airfoil (NACA 4.36/4.68/15.63 at 42.9 m/s and 3.0 degrees), it proposed 6.49/6.49/10.06. Running that shape in OpenFOAM gives a lift-to-drag ratio 33% higher than the start:

| | Start, OpenFOAM | Design, OpenFOAM | Design, Transolver |
| --- | --- | --- | --- |
| Lift coefficient | 0.764 | 1.125 | 1.071 |
| Total drag | 0.0120 | 0.0133 | 0.0058 |
| Pressure drag | 0.0042 | 0.0056 | -0.0019 |
| Skin friction | 0.0078 | 0.0077 | 0.0077 |
| Lift / drag | 63.7 | **84.5** | 186 (125 with the drag floor) |

The direction was right, the size of the gain was not: the model predicts negative pressure drag here, which is impossible, so every design still needs an OpenFOAM check. The optimiser keeps pressure drag above a textbook estimate to limit this. It is one design at one condition, and it sits at the edge of the allowed range (camber 6.5%, thickness 10%).

Setup: the dataset authors' case files, the start mesh bent with `scripts/morph_openfoam.py`, OpenFOAM 2412, 10,000 iterations. The start airfoil rerun this way matches the authors' own run at the same iteration (CD 0.011999, CL 0.7638 in both). Their run shows drag within 0.3% of its 20,000-iteration value by then.

### Demo app

`pip install -e .[demo,data]`, then `python app/app.py` and open http://127.0.0.1:7860. Choose a shape, speed and angle; the page shows the predicted flow, surface pressure, lift and drag. It runs on your computer only, and needs the prepared dataset and a trained model.

![Demo: choose a shape, speed and angle, then see the predicted flow, surface pressure, lift and drag](docs/figures/demo.gif)

This clip was recorded with the 3 models running on the laptop's processor, which takes about 2 minutes per prediction. On the GPU each model takes about 0.5 s (see Results).

New shapes reuse the mesh of a similar dataset airfoil, bent to fit. The mesh must also be turned to the new angle: its points are dense along the wake, and the model reads that density. On 24 test airfoils rebuilt from a neighbour's mesh, leaving the wake at the old angle gave a median pressure drag error of 0.0112; turning it gave 0.0018, against 0.0016 on their own meshes.

### Drag ablation (Transolver, 240 training airfoils, 20 epochs, scored on 40 held-out training airfoils)

| Variant | Skin-friction drag err. | Pressure drag err. | Total drag err. | Surf. MSE p |
| --- | --- | --- | --- | --- |
| base | 3,248% | 230% | 1,951% | 0.021 |
| near-wall features, no-slip velocity | 12% | 293% | 112% | 0.012 |
| + scaled by inlet speed | 9% | 313% | 103% | 0.011 |
| + lift/drag loss from the start | 18% | 112% | 41% | 1.03 |

Errors are medians from the official airfrans routine. In the base model the skin-friction error comes from the first 10 micrometres above the wall, which the globally scaled distance input cannot resolve. The lift/drag loss improves the totals but ruins the pressure field (surface MSE about 95 times worse), so it is not used.

### Pressure drag fine-tuning (8 extra epochs on the short near-wall model, same 40 held-out airfoils, 1 seed)

| Extra loss | Total lift err. | Pressure drag err. | Total drag err. | Surf. MSE p |
| --- | --- | --- | --- | --- |
| none (control) | 10.5% | 244% | 70% | 0.0079 |
| total lift and drag, weight 0.003 | 3.4% | 76% | 20% | 0.0162 |
| total lift and drag, weight 0.03 | 3.0% | 57% | 24% | 0.0473 |
| per-point, weighted by drag contribution | 3.3% | 87% | 33% | 0.0059 |

Started late and bounded, the lift/drag loss no longer ruins the field, but surface pressure still pays for it. The per-point loss cannot cancel errors, and it improves drag and surface pressure together. Applied to the full model, it gives the best results above.

### Candidate changes for the main model (400 training airfoils, scored on 100 held-out training airfoils, 1 seed)

| Variant | Total lift err. | Total drag err. | Pressure drag err. | Skin friction err. | Surf. MSE p | Total drag Spearman |
| --- | --- | --- | --- | --- | --- | --- |
| near-wall + drag scaling, 80 epochs | 1.9% | 22% | 67% | 4.4% | 0.0015 | 0.51 |
| + speed-independent inputs | 2.4% | 20% | 60% | 4.1% | 0.0010 | 0.56 |
| wider (width 320, 80 epochs) | 2.2% | 23% | 55% | 3.2% | 0.0012 | 0.50 |
| longer (160 epochs) | 1.6% | 17% | 51% | 2.5% | 0.0005 | 0.64 |

Width does not help. Doubling the epochs helps everywhere, which says the 80-epoch runs were undertrained; the main model already trains 140 epochs on 800 airfoils, so this is not a change to it. Speed-independent inputs cut surface pressure error by a third on familiar speeds but leave the forces within seed noise, so the `full` model was not retrained.

## Quickstart (Windows, RTX 4060 8 GB)

```bash
# 1. Environment (Python 3.11 or 3.12)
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

# Watch a run live: double-click watch_training.bat (text) or watch_dashboard.bat (charts)

# 5. Evaluate a checkpoint
python -m aerosurrogate.evaluate --ckpt runs/transolver_full_s0/model.pt --root data/Dataset --task full
```

The first training run converts the simulations to a float32 cache in `data/Dataset/npy_cache` (about 9 GB) and memory-maps it, because the official loader needs more than 16 GB of RAM for the `full` task.

## Layout

```
src/aerosurrogate/
  data.py        AirfRANS loading, normalisation, surface-preserving subsampling, synthetic data
  models/        Transolver (physics attention), near-wall wrapper, MLP; PointNet and kNN GraphSAGE (unit-tested, not benchmarked)
  train.py       one entry point, YAML configs, bf16 autocast, OneCycle, optional W&B
  evaluate.py    field MSEs, CL/CD errors, Spearman rank, inference time
  metrics.py     pressure-force integration, metric helpers
configs/         smoke (synthetic), mlp, transolver, near-wall and drag variants per task, ablations
tests/           forward/backward for every model, physics sanity checks, training smoke test
```

## What is done and what is not

- [x] Real AirfRANS data, MLP baseline, evaluation against the official airfrans force routine
- [x] Transolver and near-wall Transolver on the `full` task (3 seeds), drag fine-tuning, ablations
- [x] Unseen speeds (`reynolds`, 3 seeds, earlier and speed-independent models) and unseen angles (`aoa`, 1 seed), against the MLP
- [x] 3-model ensemble uncertainty with split-conformal calibration; calibration from training speeds only for unseen speeds (partial: 76-85% coverage for a 90% target)
- [x] Gradient-based shape design, checked in OpenFOAM (one design)
- [x] Local Gradio demo
- [ ] Graph networks (PointNet, GraphSAGE, MeshGraphNet-style) trained and benchmarked
- [ ] `scarce` task; more seeds on the out-of-distribution tasks
- [ ] Solver-in-the-loop fallback when the ensemble is unsure

## Notes on the metrics

Pressure-only CL and CD use exact weights from the airfoil mesh (`data.force_weights`) and match the pressure part of `airfrans.Simulation.force_coefficient()` on all 200 test airfoils. Total CL and CD, with wall shear, come from the official routine: `evaluate.py --official`.

## Licence, data and citation

The code is under the MIT licence (see `LICENSE`). The AirfRANS data is not included here; `scripts/download_airfrans.py` fetches it from the authors. It is released under the Open Data Commons Open Database License (ODbL) v1.0. The figures in `docs/figures` are produced from it.


Bonnet et al., *AirfRANS: High Fidelity Computational Fluid Dynamics Dataset for Approximating Reynolds-Averaged Navier–Stokes Solutions*, NeurIPS 2022 Datasets and Benchmarks. Wu et al., *Transolver: A Fast Transformer Solver for PDEs on General Geometries*, ICML 2024.
