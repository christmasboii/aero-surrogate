"""Local demo: pick an airfoil, speed and angle, see the predicted flow in about a second on a GPU.

    python app/app.py                                   # every finished copy of the main model in runs/
    python app/app.py --ckpts runs/x/model.pt --device cpu

Runs on this computer only (http://127.0.0.1:7860). Nothing is uploaded.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr  # noqa: E402

from flow import FlowPredictor, draw_fields, draw_surface, warnings_for  # noqa: E402

EXAMPLES = [[2, 4, 12, 50, 4], [4.4, 4.7, 15.6, 43, 3], [0.5, 4, 10, 80, 0], [5, 5, 18, 60, 10]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+")
    ap.add_argument("--root", default="data/Dataset")
    ap.add_argument("--device", choices=["cuda", "cpu"])
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    ckpts = args.ckpts or [str(p.parent / "model.pt") for p in sorted(Path("runs").glob("transolver_nearwall_drag_full_s*/scores.json"))]
    if not ckpts:
        raise SystemExit("no trained model found; pass --ckpts")
    flow = FlowPredictor(ckpts, args.root, args.device)
    print(f"{len(ckpts)} model(s) on {flow.device}")

    def predict(m, p, t, speed, aoa):
        t0 = time.perf_counter()
        r = flow.run(m, p, t, speed, aoa)
        took = time.perf_counter() - t0
        mean, n = r["coefs"].mean(0), len(r["coefs"])
        spread = r["coefs"].std(0, ddof=1) if n > 1 else None
        pm = lambda j, d: f"{mean[j]:.{d}f}" + (f" ± {spread[j]:.{d}f}" if n > 1 else "")
        ld = "not reliable" if mean[2] < 0 else f"{mean[0] / mean[1]:.0f}"
        text = (f"| Lift coefficient | Drag coefficient | Lift / drag |\n| --- | --- | --- |\n| **{pm(0, 3)}** | **{pm(1, 4)}** | **{ld}** |\n\n"
                + "".join(f"⚠️ {w}\n\n" for w in warnings_for(r))
                + (f"± is the spread between {n} separately trained models. " if n > 1 else "")
                + f"Took {took:.1f} s; the original OpenFOAM runs took 21 to 53 minutes.")
        return text, draw_fields(r), draw_surface(r)

    with gr.Blocks(title="AeroSurrogate") as demo:
        gr.Markdown("# AeroSurrogate\nShape a wing section and see the air around it. A neural network trained on 800 OpenFOAM simulations predicts the flow.")
        with gr.Row():
            with gr.Column(scale=1, min_width=260):
                inputs = [gr.Slider(0.5, 7, 2, step=0.1, label="Curvature (camber, % of length)"),
                          gr.Slider(2, 6.5, 4, step=0.1, label="Where the curve peaks (tenths of length)"),
                          gr.Slider(6, 19, 12, step=0.1, label="Thickness (% of length)"),
                          gr.Slider(31, 94, 50, step=1, label="Air speed (m/s)"),
                          gr.Slider(-5, 15, 4, step=0.5, label="Angle of attack (degrees)")]
                button = gr.Button("Predict the flow", variant="primary")
            with gr.Column(scale=3):
                summary = gr.Markdown()
                fields = gr.Plot(label="Flow field", show_label=False)
                surface = gr.Plot(label="Surface pressure", show_label=False)
        outputs = [summary, fields, surface]
        button.click(predict, inputs, outputs)
        gr.Examples(EXAMPLES, inputs)
        gr.Markdown("Drag is the least certain output. Check any design in OpenFOAM before relying on it.")
        demo.load(predict, inputs, outputs)
    demo.queue(max_size=8).launch(server_name="127.0.0.1", server_port=args.port, share=False, inbrowser=False)


if __name__ == "__main__":
    main()
