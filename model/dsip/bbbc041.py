"""Convert the BBBC041 malaria dataset (Broad Bioimage Benchmark Collection) into
formats the rest of the toolkit understands.

BBBC041: 1,328 Giemsa-stained thin blood smear images in the download (the website says
1,364), P. vivax, ~86,000 cells, each with a bounding box and a class. Download: https://bbbc.broadinstitute.org/BBBC041
(malaria.zip). Licence: CC BY-NC-SA 3.0, so cite it and don't use it commercially.

The download contains ``training.json``, ``test.json`` and an ``images/`` folder. Each JSON
file is a list of entries like::

    {"image": {"pathname": "/images/<id>.png", "shape": {"r": 1200, "c": 1600, "channels": 3}},
     "objects": [{"category": "red blood cell",
                  "bounding_box": {"minimum": {"r": 1057, "c": 1440},
                                   "maximum": {"r": 1158, "c": 1540}}}, ...]}

``r`` is the row (y) and ``c`` the column (x). Categories: "red blood cell", "leukocyte"
(uninfected), "ring", "trophozoite", "schizont", "gametocyte" (infected) and "difficult".

``dsip convert-bbbc041`` writes:

    <out>/train|valid|test/images/*.png     YOLO detection dataset
    <out>/train|valid|test/labels/*.txt     (use with configs/malaria_detection.yaml)
    <out>/data.yaml
    <out>/ground_truth.csv                  per-image cell counts and true parasitaemia
    <cells_out>/<image_id>/<class>/*.png    single-cell crops from the TRAIN smears only
                                            (use with configs/malaria_bbbc041_cells.yaml)

<cells_out> must be outside <out>: everything under <out> is detector data, and a single-cell
picture has no boxes, so the detector would learn that it contains no cells.

Crops never come from the valid or test smears, so ``dsip parasitaemia`` can measure the
cell classifiers on smears they have never seen, in two settings:

* ``--split valid``: a random part of the official training smears. The YOLO detector uses
  these to choose its best weights, so its scores on them are slightly optimistic.
* ``--split test``: the official BBBC041 test smears. They differ from the training smears
  (1944x1383 JPEG vs 1600x1200 PNG, mostly "ring" instead of trophozoite parasites), so they
  may also show how a method copes with different-looking smears (domain shift).
"""

from __future__ import annotations

import csv
import json
import random
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

INFECTED = ("ring", "trophozoite", "schizont", "gametocyte")
CATEGORIES = ("red blood cell", "leukocyte", *INFECTED, "difficult")

# class schemes: category -> YOLO class name (None = drop)
SCHEMES: dict[str, dict[str, str | None]] = {
    # rbc / parasitised rbc / white blood cell: what parasitaemia needs
    "simple": {
        "red blood cell": "rbc",
        "leukocyte": "wbc",
        **{c: "parasitized" for c in INFECTED},
        "difficult": None,
    },
    # keep every life-cycle stage separate (harder, much rarer classes)
    "stages": {
        "red blood cell": "rbc",
        "leukocyte": "wbc",
        **{c: c for c in INFECTED},
        "difficult": None,
    },
}


@dataclass
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    category: str

    @property
    def infected(self) -> bool:
        return self.category in INFECTED


@dataclass
class Annotated:
    path: Path
    width: int
    height: int
    boxes: list[Box] = field(default_factory=list)

    @property
    def stem(self) -> str:
        return self.path.stem


def load_annotations(json_path: str | Path, root: str | Path | None = None) -> list[Annotated]:
    """Read a BBBC041 training.json / test.json file."""
    json_path = Path(json_path)
    root = Path(root) if root else json_path.parent
    entries = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries or "image" not in entries[0]:
        raise ValueError(
            f"{json_path} does not look like a BBBC041 annotation file "
            "(expected a list of {'image': ..., 'objects': [...]} entries)"
        )
    out: list[Annotated] = []
    for e in entries:
        img = e["image"]
        path = root / str(img["pathname"]).lstrip("/\\")
        shape = img.get("shape") or {}
        h, w = shape.get("r"), shape.get("c")
        if not (h and w):
            im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if im is None:
                raise FileNotFoundError(f"Cannot read {path}")
            h, w = im.shape[:2]
        boxes = []
        for o in e.get("objects", []):
            bb = o["bounding_box"]
            cat = str(o["category"]).strip().lower()
            if cat not in CATEGORIES:
                raise ValueError(f"Unknown BBBC041 category '{cat}' in {json_path}")
            boxes.append(
                Box(
                    x1=float(bb["minimum"]["c"]),
                    y1=float(bb["minimum"]["r"]),
                    x2=float(bb["maximum"]["c"]),
                    y2=float(bb["maximum"]["r"]),
                    category=cat,
                )
            )
        out.append(Annotated(path=path, width=int(w), height=int(h), boxes=boxes))
    return out


def ground_truth_counts(a: Annotated) -> dict:
    """Cell counts and parasitaemia (% of red blood cells that are infected)."""
    c = Counter(b.category for b in a.boxes)
    infected = sum(c[k] for k in INFECTED)
    rbc_total = c["red blood cell"] + infected
    return {
        "image": a.stem,
        "cells": len(a.boxes),
        "rbc_total": rbc_total,
        "infected": infected,
        "uninfected": c["red blood cell"],
        "leukocytes": c["leukocyte"],
        "difficult": c["difficult"],
        "parasitaemia": 100.0 * infected / rbc_total if rbc_total else 0.0,
    }


def _yolo_lines(a: Annotated, scheme: dict[str, str | None], names: list[str]) -> list[str]:
    lines = []
    for b in a.boxes:
        name = scheme[b.category]
        if name is None:
            continue
        x1, x2 = max(0.0, b.x1), min(float(a.width), b.x2)
        y1, y2 = max(0.0, b.y1), min(float(a.height), b.y2)
        if x2 <= x1 or y2 <= y1:
            continue
        cx, cy = (x1 + x2) / 2 / a.width, (y1 + y2) / 2 / a.height
        w, h = (x2 - x1) / a.width, (y2 - y1) / a.height
        lines.append(f"{names.index(name)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines


def mask_cell_crop(crop: np.ndarray) -> np.ndarray:
    """Black out the background around the cell in a bounding-box crop and crop tightly to
    the cell, so crops look like the NIH malaria cell images (cell on a black background)
    AND are framed exactly like the cells cut out by ``dsip.segment`` (Cell.crop). Same
    framing matters: after resizing, size features such as area depend on it."""
    from dsip.segment import foreground_mask

    mask = foreground_mask(crop)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return crop
    # keep the component nearest the centre of the box (the annotated cell)
    h, w = mask.shape
    cy, cx = h // 2, w // 2
    centre = lab[cy, cx]
    keep = centre if centre > 0 else 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    cell = lab == keep
    out = crop.copy()
    out[~cell] = 0
    ys, xs = np.nonzero(cell)
    return out[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def _refuse_overlap(paths: list[Path]) -> None:
    """Raise if any of these folders is the same as, or inside, another one."""
    resolved = [p.resolve() for p in paths]
    for i, a in enumerate(resolved):
        for b in resolved[i + 1 :]:
            if a == b or a in b.parents or b in a.parents:
                raise ValueError(f"{a} and {b} overlap: the source, detector and cell folders must be separate")


def convert(
    src: str | Path,
    out: str | Path,
    scheme: str = "simple",
    val: float = 0.15,
    seed: int = 42,
    cells: bool = True,
    cells_out: str | Path | None = None,
    limit: int | None = None,
    overwrite: bool = False,
    normalise: bool = False,
) -> dict:
    """Convert a BBBC041 download into a YOLO detection dataset (+ single-cell crops).

    cells_out  folder for the single-cell crops; default: bbbc041_cells next to ``out``
    normalise  cut the crops from colour-normalised smears (dsip.stain.normalise_smear).
               Train on them with ``smear_normalise: true`` in the config, so new smears are
               normalised the same way. The detector images are never changed.
    """
    src, out = Path(src), Path(out)
    cells_out = Path(cells_out) if cells_out else out.parent / "bbbc041_cells"
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {sorted(SCHEMES)}")
    train_json, test_json = src / "training.json", src / "test.json"
    for p in (train_json, test_json):
        if not p.exists():
            raise FileNotFoundError(
                f"{p} not found. Point --src at the unzipped BBBC041 folder that contains "
                "training.json, test.json and images/."
            )
    targets = [out, cells_out] if cells else [out]
    # check every path before deleting anything: --overwrite must never remove the download
    _refuse_overlap([src, *targets])
    existing = [t for t in targets if t.exists() and any(t.iterdir())]
    if existing and not overwrite:
        raise FileExistsError(f"{', '.join(map(str, existing))} already exists. Use --overwrite to rebuild it.")
    for t in existing:
        shutil.rmtree(t)
    if not cells and cells_out.exists() and any(cells_out.iterdir()):
        print(f"WARNING: {cells_out} was not rebuilt and may not match the new train/valid split")

    mapping = SCHEMES[scheme]
    names = list(dict.fromkeys(v for v in mapping.values() if v is not None))
    rng = random.Random(seed)

    train = load_annotations(train_json, src)
    test = load_annotations(test_json, src)
    rng.shuffle(train)
    if limit:
        train, test = train[:limit], test[: max(1, limit // 4)]
    n_val = max(1, round(len(train) * val)) if len(train) > 1 else 0
    splits = {"valid": train[:n_val], "train": train[n_val:], "test": test}

    gt_rows, n_crops, missing = [], Counter(), 0
    for split, anns in splits.items():
        (out / split / "images").mkdir(parents=True, exist_ok=True)
        (out / split / "labels").mkdir(parents=True, exist_ok=True)
        for a in anns:
            if not a.path.exists():
                missing += 1
                continue
            shutil.copyfile(a.path, out / split / "images" / a.path.name)
            lines = _yolo_lines(a, mapping, names)
            (out / split / "labels" / f"{a.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            gt_rows.append({"split": split, **ground_truth_counts(a)})
            if cells and split == "train":
                n_crops.update(_write_crops(a, cells_out, normalise))

    (out / "data.yaml").write_text(
        yaml.safe_dump({"names": {i: n for i, n in enumerate(names)}}, sort_keys=False), encoding="utf-8"
    )
    with open(out / "ground_truth.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(gt_rows[0]) if gt_rows else ["split"])
        w.writeheader()
        w.writerows(gt_rows)

    summary = {
        "images": {s: sum(1 for r in gt_rows if r["split"] == s) for s in splits},
        "classes": names,
        "cell_crops": dict(n_crops),
        "cell_crops_normalised": bool(cells and normalise),
        "missing_images": missing,
    }
    (out / "convert_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Images per split: {summary['images']}")
    print(f"YOLO classes: {names}")
    if cells:
        print(f"Cell crops (train smears only): {dict(n_crops)} -> {cells_out}")
    if missing:
        print(f"WARNING: {missing} annotated images were not found on disk")
    print(f"Saved to {out}")
    return summary


def _write_crops(a: Annotated, crops_dir: Path, normalise: bool = False) -> Counter:
    img = cv2.imread(str(a.path), cv2.IMREAD_COLOR)
    counts: Counter = Counter()
    if img is None:
        return counts
    if normalise:
        from dsip.stain import normalise_smear

        img = normalise_smear(img)
    for i, b in enumerate(a.boxes):
        if b.category not in ("red blood cell", *INFECTED):
            continue  # crops are for the rbc classifier: skip leukocytes and "difficult"
        # pad the expert box by 10% so a tightly drawn box doesn't clip the cell edge
        px, py = 0.1 * (b.x2 - b.x1), 0.1 * (b.y2 - b.y1)
        x1, y1 = max(0, int(b.x1 - px)), max(0, int(b.y1 - py))
        x2, y2 = min(a.width, int(round(b.x2 + px))), min(a.height, int(round(b.y2 + py)))
        if x2 - x1 < 8 or y2 - y1 < 8:
            continue
        label = "parasitized" if b.infected else "uninfected"
        d = crops_dir / a.stem / label
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / f"{a.stem}_{i:03d}.png"), mask_cell_crop(img[y1:y2, x1:x2]))
        counts[label] += 1
    return counts
