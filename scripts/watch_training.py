"""Watch a training run. Read-only: it reads the log and asks the GPU for its status.

    python scripts/watch_training.py             # live text, refreshed every 10 s
    python scripts/watch_training.py --charts    # live chart window, refreshed every 30 s

Follows the run whose log in runs/ changed last, or pass --log runs/<name>.log.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e4e4e4"
PANELS = (  # log key, title, what it means, multiplier, unit, log scale
    ("train_loss", "Training loss", "what the model is minimising", 1, "", True),
    ("test/mse_surf_p", "Surface pressure error", "test airfoils, normalised squared error", 1, "", True),
    ("test/cl_rel_err_median", "Lift error", "test airfoils, median", 100, "%", False),
    ("test/cdp_rel_err_median", "Pressure drag error", "test airfoils, median", 100, "%", False),
)


def newest_log() -> Path | None:
    logs = [p for p in (ROOT / "runs").glob("*.log") if '{"epoch"' in p.read_text("utf-8", "replace")]
    return max(logs, key=lambda p: p.stat().st_mtime, default=None)


def total_epochs(stem: str) -> int | None:
    for p in (ROOT / "configs").rglob("*.yaml"):
        c = yaml.safe_load(p.read_text("utf-8"))
        if (c.get("run_name") or f"{c['model']['name']}_{c['data'].get('task', 'syn')}") == stem:
            return c["train"]["epochs"]
    return None


def read(log: Path) -> dict:
    text = log.read_text("utf-8", "replace")
    epochs, steps, prev = {}, [], None
    for line in text.splitlines():
        if not line.startswith('{"epoch"'):
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue  # line still being written
        if prev and r["epoch"] == prev["epoch"] + 1 and r["elapsed_s"] > prev["elapsed_s"]:
            r["seconds"] = r["elapsed_s"] - prev["elapsed_s"]
            steps.append(r["seconds"])
        epochs[r["epoch"]] = prev = r  # after a resume, repeated epochs replace the old ones
    rows = [epochs[k] for k in sorted(epochs)]
    total, age = total_epochs(log.stem), time.time() - log.stat().st_mtime
    done = len(rows) and rows[-1]["epoch"] + 1
    tail = text[text.rfind('{"epoch"'):]
    if "\nsaved" in tail:
        state = "Finished"
    elif "Traceback" in tail:
        state = "Stopped with an error"
    elif total and done >= total:
        state = "Training done, computing the final scores"
    elif age > 900:
        state = f"No new epoch for {age / 60:.0f} minutes, it may have stopped"
    else:
        state = "Training"
        if total and steps:  # the mean includes the pauses for test scores
            end = datetime.fromtimestamp(log.stat().st_mtime) + timedelta(
                seconds=(total - done) * statistics.mean(steps[-21:]))
            state += f", done around {end:%H:%M}"
    speed = f"{statistics.median(steps[-5:]):.0f} s per epoch" if steps else "timing the first epochs"
    return {"rows": rows, "total": total, "state": state,
            "head": f"Epoch {done} of {total or '?'}   |   {speed}   |   {state}"}


def gpu() -> str:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,power.draw,temperature.gpu,memory.used",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.split(",")
        return f"GPU: {float(out[0]):.0f}% busy, {float(out[1]):.0f} W, {float(out[2]):.0f} °C, {float(out[3]) / 1024:.1f} GB used"
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return "GPU: status not available"


def value(r, key, mult, unit) -> str:
    return f"{r[key] * mult:.1f}%" if unit else f"{r[key]:.4f}"


def text_view(args):
    while True:
        log = args.log or newest_log()
        os.system("cls" if os.name == "nt" else "clear")
        if log is None:
            print("No training log found in runs yet.")
        else:
            d = read(log)
            print(f"{log.stem}\n{d['head']}\n{gpu()}\n")
            print(f"{'epoch':>5} {'loss':>9} {'seconds':>8}   test scores (every 20 epochs)")
            for r in d["rows"][-20:]:
                scores = "   ".join(f"{t.lower()} {value(r, k, m, u)}" for k, t, _, m, u, _ in PANELS[1:] if k in r)
                print(f"{r['epoch'] + 1:>5} {r['train_loss']:>9.4f} {r.get('seconds', 0) or '':>8.6}   {scores}")
            print(f"\nLog file: {log}\nUpdated {datetime.now():%H:%M:%S}. Closing this window does not stop training.")
        if args.once:
            return
        time.sleep(10)


def chart_view(args):
    import matplotlib

    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, MultipleLocator, NullLocator

    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK,
                         "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), num="Training progress")
    fig.subplots_adjust(left=0.07, right=0.97, top=0.79, bottom=0.08, hspace=0.5, wspace=0.18)
    head = [fig.text(0.07, y, "", fontsize=s, color=c, weight=w)
            for y, s, c, w in ((0.945, 15, INK, "bold"), (0.905, 11, INK, "normal"), (0.872, 10, MUTED, "normal"))]
    state = {}

    def draw():
        log = args.log or newest_log()
        if log is None:
            head[0].set_text("No training log found in runs yet")
            return
        d = read(log)
        for t, s in zip(head, (log.stem, d["head"], f"{gpu()}   |   updated {datetime.now():%H:%M:%S}")):
            t.set_text(s)
        for ax, (key, title, sub, mult, unit, logy) in zip(axes.flat, PANELS):
            pts = [(r["epoch"] + 1, r[key] * mult, value(r, key, mult, unit)) for r in d["rows"] if key in r]
            ax.clear()
            ax.set_title(title + (f"   {pts[-1][2]}" if pts else ""), loc="left", fontsize=12, weight="bold", pad=22)
            ax.text(0, 1.04, f"{sub}, lower is better", transform=ax.transAxes, color=MUTED, fontsize=9)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.grid(axis="y", color=GRID, linewidth=1)
            ax.set_axisbelow(True)
            ax.tick_params(length=0)
            ax.set_xlim(0, (d["total"] or (pts[-1][0] if pts else 1)) * 1.02)
            ax.xaxis.set_major_locator(MultipleLocator(20) if (d["total"] or 0) >= 60 else MaxNLocator(7, integer=True))
            ax.set_xlabel("epoch", color=MUTED, fontsize=9)
            if not pts:
                ax.text(0.5, 0.5, "first score after 20 epochs", transform=ax.transAxes, ha="center", color=MUTED)
                ax.set_yticks([])
            else:
                x, y = [p[0] for p in pts], [p[1] for p in pts]
                ax.plot(x, y, color=BLUE, linewidth=2, solid_capstyle="round", marker="o" if len(x) < 25 else None, markersize=7)
                ax.plot(x[-1:], y[-1:], "o", color=BLUE, markersize=8, markeredgecolor="white", markeredgewidth=1.5)
                if logy:
                    ax.set_yscale("log")
                    ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
                    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                    ax.yaxis.set_minor_locator(NullLocator())
                else:
                    ax.set_ylim(0, max(y) * 1.1)
                    ax.yaxis.set_major_locator(MaxNLocator(5))
                    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _, u=unit: f"{v:g}{u}"))
            tip = ax.annotate("", (0, 0), xytext=(0, 14), textcoords="offset points", ha="center", fontsize=9, zorder=9,
                              bbox={"boxstyle": "round,pad=0.4", "fc": "white", "ec": GRID}, visible=False)
            state[ax] = (pts, tip)
        fig.canvas.draw_idle()

    def hover(ev):
        for ax, (pts, tip) in state.items():
            show = ev.inaxes is ax and bool(pts)
            if show:
                p = min(pts, key=lambda q: abs(q[0] - ev.xdata))
                tip.xy = p[:2]
                tip.set_text(f"epoch {p[0]}: {p[2]}")
            if show or tip.get_visible():
                tip.set_visible(show)
                fig.canvas.draw_idle()

    draw()
    if args.save:
        fig.savefig(args.save, dpi=110)
        return
    fig.canvas.mpl_connect("motion_notify_event", hover)
    timer = fig.canvas.new_timer(interval=30000)
    timer.add_callback(draw)
    timer.start()
    plt.show()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--charts", action="store_true")
    ap.add_argument("--log", type=Path)
    ap.add_argument("--once", action="store_true", help="print the text view once and exit")
    ap.add_argument("--save", help="write the charts to an image and exit")
    a = ap.parse_args()
    try:
        chart_view(a) if a.charts or a.save else text_view(a)
    except KeyboardInterrupt:
        pass
