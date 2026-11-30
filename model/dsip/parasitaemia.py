"""Parasitaemia (% of red blood cells that are infected) on whole blood smears: the
classical pipeline vs the YOLO detector, both scored against the BBBC041 ground truth.

Classical:  dsip.segment (Otsu + watershed)  ->  cut out every cell  ->  features + SVM/RF
Detector:   YOLO trained with configs/malaria_detection.yaml  ->  count rbc vs parasitized boxes

    dsip parasitaemia --data data/raw/bbbc041_yolo \\
        --classical runs/malaria_bbbc041_cells/classical_svm_<time> \\
        --detector-config configs/malaria_detection.yaml

Outputs (in --out, default runs/parasitaemia/<time>/): per_image.csv, summary.json,
parasitaemia_scatter.png and a few overlay images showing which cells were called infected.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np

from dsip.bbbc041 import INFECTED
from dsip.preprocess import IMAGE_EXTENSIONS, load_image, save_image
from dsip.segment import draw_cells, segment_cells

INFECTED_NAMES = {"parasitized", *INFECTED}
UNINFECTED_NAMES = {"rbc", "red blood cell", "uninfected"}


def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def match_count(pred: np.ndarray, gt: np.ndarray, iou: float = 0.5) -> int:
    """Number of predicted boxes matched one-to-one to a ground-truth box (greedy by IoU)."""
    m = _iou_matrix(pred, gt)
    tp = 0
    while m.size and m.max() >= iou:
        i, j = np.unravel_index(int(np.argmax(m)), m.shape)
        tp += 1
        m[i, :] = -1
        m[:, j] = -1
    return tp


def _gt_boxes(label_file: Path, w: int, h: int) -> np.ndarray:
    rows = []
    if label_file.exists():
        for line in label_file.read_text().split("\n"):
            p = line.split()
            if len(p) == 5:
                cx, cy, bw, bh = (float(v) for v in p[1:])
                rows.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return np.array(rows).reshape(-1, 4)


def _par(infected: int, total: int) -> float:
    return 100.0 * infected / total if total else 0.0


def _summary(rows: list[dict], method: str) -> dict:
    gt = np.array([r["gt_parasitaemia"] for r in rows])
    est = np.array([r[f"{method}_parasitaemia"] for r in rows])
    err = est - gt
    gt_cells = np.array([r["gt_rbc_total"] for r in rows])
    est_cells = np.array([r[f"{method}_rbc_total"] for r in rows])
    gt_pos, est_pos = np.array([r["gt_infected"] > 0 for r in rows]), np.array([r[f"{method}_infected"] > 0 for r in rows])
    tp, tn = int(np.sum(gt_pos & est_pos)), int(np.sum(~gt_pos & ~est_pos))
    fp, fn = int(np.sum(~gt_pos & est_pos)), int(np.sum(gt_pos & ~est_pos))
    s = {
        "parasitaemia_MAE_points": float(np.abs(err).mean()),
        "parasitaemia_RMSE_points": float(np.sqrt((err**2).mean())),
        "parasitaemia_bias_points": float(err.mean()),
        "parasitaemia_pearson_r": float(np.corrcoef(gt, est)[0, 1]) if len(rows) > 2 and gt.std() and est.std() else None,
        "cell_count_MAE": float(np.abs(est_cells - gt_cells).mean()),
        "cell_count_MAPE_percent": float(np.mean(np.abs(est_cells - gt_cells) / np.maximum(gt_cells, 1)) * 100),
        "smear_positive": {
            "TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "sensitivity": tp / (tp + fn) if tp + fn else None,
            "specificity": tn / (tn + fp) if tn + fp else None,
        },
        "seconds_per_image": float(np.mean([r[f"{method}_seconds"] for r in rows])),
    }  # fmt: skip
    if f"{method}_matched_cells" in rows[0]:
        tp_c = sum(r[f"{method}_matched_cells"] for r in rows)
        n_pred = sum(r[f"{method}_cells_found"] for r in rows)
        n_gt = sum(r["gt_boxes"] for r in rows)
        p, rcl = tp_c / max(n_pred, 1), tp_c / max(n_gt, 1)
        s["cell_localisation_IoU50"] = {"precision": p, "recall": rcl, "f1": 2 * p * rcl / max(p + rcl, 1e-9)}
    return s


def _scatter(rows: list[dict], methods: list[str], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(methods), figsize=(5 * len(methods), 4.8), squeeze=False)
    gt = np.array([r["gt_parasitaemia"] for r in rows])
    hi = max(1.0, gt.max(), *(max(r[f"{m}_parasitaemia"] for r in rows) for m in methods)) * 1.05
    for ax, m in zip(axes[0], methods):
        est = np.array([r[f"{m}_parasitaemia"] for r in rows])
        ax.scatter(gt, est, s=14, alpha=0.7)
        ax.plot([0, hi], [0, hi], "k--", lw=0.8, label="perfect")
        ax.set_xlim(0, hi)
        ax.set_ylim(0, hi)
        ax.set_xlabel("True parasitaemia (%)")
        ax.set_ylabel("Estimated parasitaemia (%)")
        ax.set_title(f"{m}: MAE {np.abs(est - gt).mean():.2f} points")
        ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "parasitaemia_scatter.png", dpi=150)
    plt.close(fig)


def run(
    data: str | Path,
    split: str = "test",
    classical: str | Path | None = None,
    detector: str | Path | None = None,
    detector_config: str | Path | None = None,
    out: str | Path | None = None,
    threshold: float | None = None,
    conf: float = 0.25,
    limit: int | None = None,
    overlays: int = 5,
    segment_kwargs: dict | None = None,
) -> dict:
    data = Path(data)
    img_dir = data / split / "images"
    if not img_dir.exists():
        raise FileNotFoundError(f"{img_dir} not found. Run `dsip convert-bbbc041` first and point --data at its output.")
    gt_csv = data / "ground_truth.csv"
    if not gt_csv.exists():
        raise FileNotFoundError(f"{gt_csv} not found (made by `dsip convert-bbbc041`)")
    with open(gt_csv, encoding="utf-8") as f:
        gt = {r["image"]: r for r in csv.DictReader(f)}

    methods: list[str] = []
    clf = None
    if classical:
        from dsip.classical import ClassicalModel

        clf = ClassicalModel(classical)
        if threshold is None:
            threshold = clf.threshold
        methods.append("classical")
    det, det_run = None, None
    if detector or detector_config:
        from dsip.config import resolve_run
        from dsip.predict import Predictor

        det_run, dcfg = resolve_run(str(detector) if detector else None, str(detector_config) if detector_config else None)
        det = Predictor(dcfg, det_run, conf=conf)
        methods.append("detector")
    if not methods:
        raise ValueError("Give --classical <run dir> and/or --detector <run dir> / --detector-config <config>")

    out = Path(out) if out else Path("runs/parasitaemia") / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in img_dir.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS and f.stem in gt)
    if limit:
        files = files[:limit]
    if not files:
        raise ValueError(f"No annotated images in {img_dir}")
    print(f"Estimating parasitaemia on {len(files)} {split} smears with: {', '.join(methods)}")

    rows = []
    for k, f in enumerate(files):
        img = load_image(f)
        h, w = img.shape[:2]
        g = gt[f.stem]
        gt_boxes = _gt_boxes(data / split / "labels" / f"{f.stem}.txt", w, h)
        row = {
            "image": f.name,
            "gt_rbc_total": int(g["rbc_total"]),
            "gt_infected": int(g["infected"]),
            "gt_parasitaemia": float(g["parasitaemia"]),
            "gt_boxes": len(gt_boxes),
        }
        if clf is not None:
            t = time.time()
            seg = segment_cells(img, **(segment_kwargs or {}))
            scores = clf.positive_scores([c.crop(img) for c in seg.cells])
            infected = scores >= threshold
            boxes = np.array([[c.x1, c.y1, c.x2, c.y2] for c in seg.cells]).reshape(-1, 4)
            row.update(
                classical_cells_found=seg.count,
                classical_rbc_total=seg.count,
                classical_infected=int(infected.sum()),
                classical_parasitaemia=_par(int(infected.sum()), seg.count),
                classical_matched_cells=match_count(boxes, gt_boxes),
                classical_seconds=time.time() - t,
            )
            if k < overlays:
                colors = {c.id: ((0, 0, 255) if inf else (0, 200, 0)) for c, inf in zip(seg.cells, infected)}
                save_image(out / f"{f.stem}_classical.png", draw_cells(img, seg, colors))
        if det is not None:
            t = time.time()
            pboxes, annotated = det.detect(det.preprocess(img))
            n_inf = sum(b["class"] in INFECTED_NAMES for b in pboxes)
            n_rbc = sum(b["class"] in UNINFECTED_NAMES for b in pboxes) + n_inf
            arr = np.array([[b["x1"], b["y1"], b["x2"], b["y2"]] for b in pboxes]).reshape(-1, 4)
            row.update(
                detector_cells_found=len(pboxes),
                detector_rbc_total=n_rbc,
                detector_infected=n_inf,
                detector_parasitaemia=_par(n_inf, n_rbc),
                detector_matched_cells=match_count(arr, gt_boxes),
                detector_seconds=time.time() - t,
            )
            if k < overlays:
                save_image(out / f"{f.stem}_detector.png", annotated)
        rows.append(row)
        if (k + 1) % 20 == 0:
            print(f"  {k + 1}/{len(files)}", flush=True)

    with open(out / "per_image.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    summary = {
        "split": split,
        "n_images": len(rows),
        "threshold": threshold,
        "classical_run": str(classical) if classical else None,
        "detector_run": str(det_run) if det_run else None,
        **{m: _summary(rows, m) for m in methods},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _scatter(rows, methods, out)

    print(f"\n{'':<30}" + "".join(f"{m:>14}" for m in methods))
    for key, label in (
        ("parasitaemia_MAE_points", "parasitaemia MAE (points)"),
        ("parasitaemia_bias_points", "parasitaemia bias (points)"),
        ("cell_count_MAE", "cell count MAE"),
        ("seconds_per_image", "seconds / image"),
    ):
        print(f"{label:<30}" + "".join(f"{summary[m][key]:>14.3f}" for m in methods))
    for m in methods:
        sp = summary[m]["smear_positive"]
        loc = summary[m].get("cell_localisation_IoU50", {})
        print(
            f"{m}: smear-level sensitivity={sp['sensitivity']}, specificity={sp['specificity']}; "
            f"cell localisation F1={loc.get('f1', float('nan')):.3f}"
        )
    print(f"\nSaved per_image.csv, summary.json and plots to {out}")
    return summary
