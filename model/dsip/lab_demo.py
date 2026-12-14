"""One web page for the whole lab: a home page with a card per project, and a tab per project
(malaria smears, tuberculosis X-rays, breast cancer tissue).

    pip install -e ".[demo]"
    dsip lab-demo \\
        --malaria-classical runs/malaria_bbbc041_cells_norm/classical_rf_<time> --malaria-samples data/demo_smears \\
        --tb-run runs/tb_nlm/yolo --tb-classical runs/tb_nlm/classical_rf_<time> --tb-samples data/demo_cxr \\
        [--breast-run runs/breast_breakhis/<time>]

The malaria and TB tabs are the projects' own demos (``dsip smear-demo``, ``dsip tb-demo``), so
they behave the same as when run alone. Breast cancer shows its plan until a trained run is
given. Leave out a project's options to leave out its tab.
"""

from __future__ import annotations

import html
import inspect
from pathlib import Path

from dsip import breast_demo, smear_demo, tb_demo

HOME_CSS = """
.home-title { font-size: 2.4rem; line-height: 1.1; font-weight: 700; margin: .6rem 0 .3rem; color: #14202e; }
.home-lead { font-size: 1.1rem; color: #14202e; max-width: 80ch; margin: 0 0 1rem; }
.home-card { background: #fff; border-top: 8px solid var(--accent, #1f3a5a); padding: 1rem 1.2rem; height: 340px; overflow: auto; color: #14202e; }
@media (max-width: 900px) { .home-card { height: auto; } }
.home-card h2 { font-size: 1.5rem; margin: 0 0 .4rem; color: var(--accent, #1f3a5a); }
.home-card p { font-size: 1.02rem; margin: 0 0 .55rem; color: #14202e; }
.home-card .finding { font-weight: 700; }
.home-card .tag { display: inline-block; background: #eef1f5; padding: .15rem .5rem; font-size: .9rem; margin-bottom: .5rem; }
.home-card.malaria { --accent: #5a2a82; } .home-card.tb { --accent: #1f3a5a; } .home-card.breast { --accent: #9b2c5e; }
.home-foot { font-size: .95rem; color: #3a4757; margin-top: 1rem; }
.back-btn { max-width: 220px; }
"""

PROJECTS = {
    "malaria": ("Malaria: blood smears", "malaria"),
    "tb": ("Tuberculosis: chest X-rays", "tb"),
    "breast": ("Breast cancer: tissue", "breast"),
}


def _card(kind: str, title: str, tag: str, what: str, finding: str) -> str:
    return (
        f'<div class="home-card {kind}"><span class="tag">{html.escape(tag)}</span><h2>{html.escape(title)}</h2>'
        f"<p>{html.escape(what)}</p><p class=finding>{html.escape(finding)}</p></div>"
    )


def _tb_finding(report: dict | None) -> str:
    m = (report or {}).get("by_source", {}).get("montgomery")
    if m and m.get("roc_auc") is not None:
        return f"AUC {m['roc_auc']:.2f} on {m['n']} X-rays from a hospital the model never saw (0.99 on a dataset with shortcuts)."
    return "Tested on a hospital the model never trained on."


def _breast_finding(breast: dict | None) -> str:
    if not (breast or {}).get("pred"):
        return "Model in progress: the plan and the setup are ready."
    p = Path(breast["run_dir"]) / "eval_test" / "metrics.json" if breast.get("run_dir") else None
    if p and p.exists():
        import json

        m = json.loads(p.read_text(encoding="utf-8"))
        t = m.get("at_threshold", {})
        return (f"AUC {m['roc_auc']:.2f} on {m['n_images']:,} test images from unseen patients: finds "
                f"{t['sensitivity']:.0%} of cancers, but clears only {t['specificity']:.0%} of benign tissue.")  # fmt: skip
    return "Live classifier."


def build(malaria: dict | None = None, tb: dict | None = None, breast: dict | None = None):
    """The Gradio page (not launched). ``malaria`` / ``tb`` / ``breast``: keyword arguments of
    the projects' ``contents`` functions (without ``page``); None leaves the project out."""
    import gradio as gr

    shown = {k: v for k, v in (("malaria", malaria), ("tb", tb), ("breast", breast)) if v}
    if not shown:
        raise ValueError("Nothing to show: give the options of at least one project")
    cards = {
        "malaria": _card(
            "malaria", "Malaria", "Blood smear microscopy",
            "Finds every red cell in a smear photo, marks the infected ones and estimates the parasitaemia. "
            "Classical segmentation + SVM / Random Forest, compared with a YOLO detector.",
            "Works on smears like the training ones; new-looking smears (other stain, camera) are much harder.",
        ),  # fmt: skip
        "tb": _card(
            "tb", "Tuberculosis", "Chest X-rays",
            "Finds the lungs, crops and equalises the X-ray, and scores it for TB. "
            "Checks first that the label can't be read from how the files were made (shortcut learning).",
            _tb_finding((tb or {}).get("report")),
        ),  # fmt: skip
        "breast": _card(
            "breast", "Breast cancer", "Tissue microscopy (H&E)",
            "Classifies stained breast tumour images as benign or malignant, with every patient's images kept in one split.",
            _breast_finding(breast),
        ),  # fmt: skip
    }

    css = smear_demo.CSS + tb_demo.CSS + breast_demo.CSS + HOME_CSS  # each scoped to its own classes
    style = {"css": css, "theme": gr.themes.Base(primary_hue="blue", radius_size="none")}
    here = {k: v for k, v in style.items() if k in inspect.signature(gr.Blocks.__init__).parameters}
    with gr.Blocks(title="DSIP Lab: medical image analysis", **here) as page:
        with gr.Tabs(selected="home") as tabs:
            with gr.Tab("Home", id="home"):
                gr.HTML(
                    '<h1 class="home-title">DSIP Lab: medical image analysis</h1>'
                    '<p class="home-lead">Three student projects that look for disease in medical images with '
                    "image processing and machine learning. Choose a project, or use the tabs at the top. "
                    "Not for diagnosing patients.</p>"
                )
                opens = {}
                with gr.Row():
                    for key in shown:
                        with gr.Column(min_width=280):
                            gr.HTML(cards[key])
                            opens[key] = gr.Button(f"Open {PROJECTS[key][0].split(':')[0].lower()} →", variant="primary")
            backs = []
            for key, kwargs in shown.items():
                with gr.Tab(PROJECTS[key][0], id=PROJECTS[key][1]):
                    backs.append(gr.Button("← All projects", size="sm", elem_classes="back-btn"))
                    if key == "malaria":
                        smear_demo.contents(page, **kwargs)
                    elif key == "tb":
                        tb_demo.contents(page, **kwargs)
                    else:
                        breast_demo.contents(page, **kwargs)
        for key, btn in opens.items():
            btn.click(lambda k=key: gr.Tabs(selected=PROJECTS[k][1]), None, tabs)
        for btn in backs:
            btn.click(lambda: gr.Tabs(selected="home"), None, tabs)
        page.load(None, None, None, js="() => document.body.classList.remove('dark')")
    page.dsip_launch = {k: v for k, v in style.items() if k not in here}
    return page


def lab_demo(
    malaria_classical: str | Path | None = None,
    malaria_detector: str | Path | None = None,
    malaria_detector_config: str | Path | None = None,
    malaria_samples: str | Path | None = None,
    malaria_note: str = "",
    tb_run: str | Path | None = None,
    tb_config: str | Path | None = None,
    tb_classical: str | Path | None = None,
    tb_samples: str | Path | None = None,
    tb_note: str = "",
    breast_config: str | Path | None = breast_demo.DEFAULT_CONFIG,
    breast_run: str | Path | None = None,
    breast_samples: str | Path | None = None,
    explain: bool = True,
    share: bool = False,
    port: int = 7860,
) -> None:
    try:
        import gradio  # noqa: F401
    except ImportError as e:
        raise ImportError('The demo needs gradio: pip install -e ".[demo]"') from e
    if share:
        print(smear_demo.SHARE_WARNING)
    malaria = tb = breast = None
    if malaria_classical:
        clf, det, examples, method = smear_demo.load_models(malaria_classical, malaria_detector, malaria_detector_config, malaria_samples)
        malaria = {"clf": clf, "det": det, "samples": examples, "note": malaria_note, "method": method}
    if tb_run or tb_config:
        pred, clf, examples, report, name = tb_demo.load_models(tb_run, tb_config, tb_classical, tb_samples)
        tb = {"pred": pred, "clf": clf, "samples": examples, "report": report, "note": tb_note, "classical_name": name, "explain": explain}
    if breast_run or (breast_config and Path(breast_config).exists()):
        cfg, pred, run_dir = breast_demo.load_models(breast_config, breast_run)
        breast = {"cfg": cfg, "pred": pred, "run_dir": run_dir, "samples": breast_demo.load_samples(breast_samples) if pred else []}
    page = build(malaria, tb, breast)
    page.launch(
        share=share,
        server_name="127.0.0.1",
        server_port=port,
        max_file_size="20mb",
        show_error=True,
        allowed_paths=[str(Path(p).resolve()) for p in (malaria_samples, tb_samples, breast_samples) if p] or None,
        **page.dsip_launch,
    )
