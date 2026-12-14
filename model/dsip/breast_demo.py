"""Breast cancer section of the lab demo: H&E microscopy images, benign vs malignant.

Without a trained run it shows the plan (dataset, method, how to train), marked as in progress.
Given a run (``dsip lab-demo --breast-run runs/breast_breakhis/<time>``) it classifies uploaded
images with that run's own preprocessing and shows its test results.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import cv2
import numpy as np

DEFAULT_CONFIG = "configs/breast_histopathology_breakhis.yaml"

CSS = """
.br-page { --ink: #2b1630; --rose: #9b2c5e; --paper: #f7e9f0; --teal: #2f7f79; color: var(--ink); }
.br-title { font-size: 2.1rem; line-height: 1.15; font-weight: 700; margin: .4rem 0 .3rem; color: var(--rose); }
.br-lead { font-size: 1.05rem; color: var(--ink); max-width: 75ch; margin: .3rem 0 0; }
.br-card { background: var(--paper); border-left: 8px solid var(--rose); padding: 1.1rem 1.3rem; color: var(--ink); }
.br-card p, .br-card li { font-size: 1.05rem; color: var(--ink); margin: 0 0 .5rem; }
.br-card .answer { font-size: 1.9rem; line-height: 1.15; font-weight: 700; margin-bottom: .6rem; }
.br-card .status { display: inline-block; background: #fff4d6; padding: .2rem .6rem; font-weight: 700; margin-bottom: .8rem; }
.br-card table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
.br-card th, .br-card td { padding: .35rem .3rem !important; border: 0 !important; border-bottom: 1px solid #d9b3c6 !important;
  text-align: right !important; background: none !important; color: var(--ink) !important; font-weight: 400; }
.br-card th:first-child { text-align: left !important; }
.br-card code { background: #fff; padding: 0 .25rem; }
.br-section { font-size: 1.35rem; font-weight: 700; color: var(--rose); margin: 1.2rem 0 .1rem; }
"""


def plan_html(cfg) -> str:
    """What the breast project will do, from its config (shown until a model is trained)."""
    data = cfg.raw.get("data", {})
    steps = ", ".join(next(iter(s)) if isinstance(s, dict) else str(s) for s in cfg.preprocess) or "none"
    group = "patient-grouped (all images of one patient in one split)" if data.get("group_pattern") else "per image"
    return (
        '<div class="br-card"><span class="status">Model in progress</span>'
        "<p><strong>Task:</strong> classify H&amp;E-stained breast tumour microscopy images as benign or malignant.</p>"
        "<p><strong>Data:</strong> BreakHis (Spanhol et al., 2016): 7,909 images from 82 patients at 40x-400x "
        "magnification, 2,480 benign and 5,429 malignant.</p>"
        f"<p><strong>Split:</strong> {html.escape(group)}, so the test patients are never seen in training.</p>"
        f"<p><strong>Preprocessing:</strong> {html.escape(steps)}.</p>"
        f"<p><strong>Model:</strong> {html.escape(cfg.model)}, judged by balanced accuracy, sensitivity and specificity "
        "(the classes are unbalanced: 31% benign).</p>"
        f"<p><strong>Config:</strong> <code>{html.escape(str(getattr(cfg, '_path', DEFAULT_CONFIG)))}</code>. "
        "Once trained, start the demo with <code>--breast-run runs/breast_breakhis/&lt;time&gt;</code> and this "
        "tab classifies uploaded images.</p></div>"
    )


def metrics_html(run_dir: Path) -> str:
    p = Path(run_dir) / "eval_test" / "metrics.json"
    if not p.exists():
        return '<p class="br-lead">No test results for this run yet (run <code>dsip evaluate</code> on it).</p>'
    m = json.loads(p.read_text(encoding="utf-8"))
    t = m.get("at_threshold", {})
    rows = [
        ("Test images", f"{m.get('n_images', '-')}"),
        ("Balanced accuracy", f"{m['balanced_accuracy']:.2f}" if "balanced_accuracy" in m else "-"),
        ("AUC", f"{m['roc_auc']:.2f}" if m.get("roc_auc") is not None else "-"),
        ("Malignant found (sensitivity)", f"{t['sensitivity']:.0%}" if "sensitivity" in t else "-"),
        ("Benign cleared (specificity)", f"{t['specificity']:.0%}" if "specificity" in t else "-"),
    ]
    body = "".join(f'<tr><th scope="row">{a}</th><td>{b}</td></tr>' for a, b in rows)
    return f'<div class="br-card"><table><tbody>{body}</tbody></table></div>'


def result_html(scores: dict[str, float], positive: str, threshold: float) -> str:
    p = float(scores.get(positive, 0.0))
    answer = "Looks malignant" if p >= threshold else "Looks benign"
    body = "".join(f'<tr><th scope="row">{html.escape(k)}</th><td>{v:.2f}</td></tr>' for k, v in sorted(scores.items()))
    return (
        f'<div class="br-card"><p class="answer">{answer}</p>'
        f"<p>Malignant score <strong>{p:.2f}</strong> (called malignant from {threshold:.2f})</p>"
        f"<table><tbody>{body}</tbody></table></div>"
    )


def contents(page, cfg, pred=None, run_dir: Path | None = None) -> None:
    """Add the breast section to ``page``. ``pred``: a dsip.predict.Predictor, or None for the plan."""
    import gradio as gr

    with gr.Column(elem_classes="br-page"):
        gr.HTML(
            '<h1 class="br-title">Breast cancer in tissue microscopy</h1>'
            '<p class="br-lead">Is a stained breast tissue image benign or malignant? '
            "Student project: not for diagnosing patients.</p>"
        )
        if pred is None:
            gr.HTML(plan_html(cfg))
            return
        positive = cfg.positive_class or pred.names[-1]
        with gr.Row():
            with gr.Column(scale=3, min_width=420):
                upload = gr.Image(label="Upload a tissue image (H&E)", type="numpy", sources=["upload"], height=360)
                seen = gr.Image(label="What the model sees (after preprocessing)", interactive=False, height=300)
            with gr.Column(scale=2, min_width=340):
                answer = gr.HTML('<div class="br-card"><p>Upload a tissue image to start.</p></div>')
                threshold = gr.Slider(0.01, 0.99, value=0.5, step=0.01, label="Score needed to call it malignant")
        gr.HTML('<h2 class="br-section">How good is this model?</h2>')
        gr.HTML(metrics_html(run_dir) if run_dir else "")
        state = gr.State(None)

        def run(image, t):
            if image is None:
                return None, None, '<div class="br-card"><p>Upload a tissue image to start.</p></div>'
            bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            x = pred.preprocess(bgr.astype(np.uint8))
            _, scores = pred.classify(x)
            return scores, cv2.cvtColor(x, cv2.COLOR_BGR2RGB), result_html(scores, positive, t)

        def rethreshold(scores, t):
            return result_html(scores, positive, t) if scores else gr.update()

        upload.upload(run, [upload, threshold], [state, seen, answer])
        threshold.release(rethreshold, [state, threshold], answer)


def load_models(config: str | Path | None = None, run: str | Path | None = None):
    """(config, predictor or None, run folder or None). With ``run``, its own saved config is used."""
    from dsip.config import load_config, resolve_run

    if run:
        run_dir, cfg = resolve_run(str(run), str(config) if config else None)
        from dsip.predict import Predictor

        return cfg, Predictor(cfg, run_dir), run_dir
    path = Path(config or DEFAULT_CONFIG)
    cfg = load_config(path)
    cfg._path = path
    return cfg, None, None
