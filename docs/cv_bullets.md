# CV bullets: AeroSurrogate

Every number below is in the README and comes from a saved score file (`python scripts/check_readme_numbers.py` prints them).

- Built a neural surrogate for RANS airflow around airfoils (Transolver physics-attention transformer, 3.9M parameters, PyTorch) on the AirfRANS benchmark: predicts the full velocity, pressure and turbulence field on ~200k-point meshes in 0.5 s, about 2,700 times faster than the reference OpenFOAM run, with 0.7% median lift error and 7.6% total drag error over 3 seeds on 200 test airfoils.
- Diagnosed why drag predictions failed (skin-friction error of 1,950%) as an input-resolution problem in the first 10 micrometres above the wall; designed near-wall distance features, an exact no-slip constraint and a drag-weighted fine-tuning loss, cutting skin-friction error to 1.1% and pressure drag error from 40% to 23%, with ablations for each change.
- Quantified when the model can be trusted: a 3-model ensemble whose disagreement flags bad predictions (dropping the 20% least certain airfoils cuts mean drag error by 39%), split-conformal calibration from 75% to 90% interval coverage, and out-of-distribution tests on unseen speeds and angles, where it keeps lift error at 1.7% (3 seeds) and 3.8% against 9.9% and 8.4% for an MLP baseline.
- Used the differentiable surrogate for gradient-based airfoil shape design and verified the result in my own OpenFOAM simulation: a 33% higher lift-to-drag ratio (63.7 to 84.5), while documenting where the surrogate's drag estimate was wrong.
