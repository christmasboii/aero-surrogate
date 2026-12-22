"""Print every README results number from the saved scores, to check by eye against the tables."""
import json, re, sys
from pathlib import Path
import numpy as np

R = Path("runs")
def load(name):
    d = json.loads((R / name / "scores.json").read_text())
    log = R / f"{name.replace('_s0', '')}_official.log"   # older runs logged the official scores separately
    for extra in (log, R / "mlp_official.log", R / "transolver_official.log"):
        if extra.exists() and extra.stem.split("_")[0] in name and "official_cd_rel_err_median" not in d:
            t = extra.read_text(errors="replace")
            try: d |= json.loads(t[t.find("{"): t.rfind("}") + 1])
            except Exception: pass
    return d

def row(label, ds):
    def f(k, scale=1.0):
        v = [d.get(k, np.nan) * scale for d in ds]
        return f"{np.mean(v):.4g}" + (f"±{np.std(v, ddof=1):.2g}" if len(v) > 1 else "")
    print(f"{label:28s} volp {f('mse_vol_p')} surfp {f('mse_surf_p')} CLp {f('cl_rel_err_median',100)}% CLrho {f('cl_spearman')} ms {f('infer_ms_median')}"
          f" | CL {f('official_cl_rel_err_median',100)}% CD {f('official_cd_rel_err_median',100)}% CDv {f('official_cdv_rel_err_median',100)}%"
          f" CDp {f('official_cdp_rel_err_median',100)}% CDrho {f('official_cd_spearman')} CDprho {f('official_cdp_spearman')}")

print("== full task")
row("MLP", [load("mlp_full_s0")])
row("Transolver", [load("transolver_full_s0")])
row("near-wall x3", [load(f"transolver_nearwall_full_s{s}") for s in range(3)])
row("drag x3", [load(f"transolver_nearwall_drag_full_s{s}") for s in range(3)])
u = json.loads((R / "uncertainty_full.json").read_text())
print("ensemble", {k: round(u[k]["rel_err_median_ensemble"] * 100, 2) for k in ("cl", "cd", "cdp", "cdv")}, "CD rank", round(u["cd"]["rank_ensemble"], 3))
print("uncertainty", {k: (round(u[k]["spearman"], 2), round((u[k]["error_kept80"] - 1) * 100), u[k]["coverage90_raw"], round(u[k]["coverage90_calibrated"], 3)) for k in ("cl", "cd", "cdp", "cdv")}, u["pressure_field"])
print("== reynolds")
row("MLP", [load("mlp_reynolds_s0")]); row("drag", [load("transolver_nearwall_drag_reynolds_s0")])
print("== aoa")
row("MLP", [load("mlp_aoa_s0")]); row("near-wall", [load("transolver_nearwall_aoa_s0")]); row("drag", [load("transolver_nearwall_drag_aoa_s0")])
print("== ablations")
for n in sorted(p.name for p in R.glob("abl_*")):
    if (R / n / "scores.json").exists(): row(n, [load(n)])
for f in ("design_drag_s0.json", "openfoam/results.txt"):
    p = R / f
    if p.exists(): print("==", f); print(p.read_text()[:1500])
