"""Tests for the classical malaria pipeline: BBBC041 conversion, segmentation, features,
SVM/RF classifier and parasitaemia. Synthetic smears only: no downloads, no YOLO."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from dsip.config import from_dict
from dsip.features import FEATURE_NAMES, _glcm, _glcm_props, cell_mask, extract
from dsip.preprocess import save_image
from dsip.segment import segment_cells

BACKGROUND = (225, 222, 232)  # BGR: pale slide
CELL = (175, 145, 205)  # pink red blood cell
PARASITE = (120, 40, 95)  # dark purple chromatin


def _smear(seed: int, n_cells: int = 14, size: int = 420, r: int = 22, touching: int = 3, infected_frac: float = 0.3):
    """Draw a synthetic smear. Returns the image and boxes [(x1, y1, x2, y2, infected)]."""
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), BACKGROUND, np.uint8)
    centres: list[tuple[int, int]] = []
    tries = 0
    while len(centres) < n_cells and tries < 5000:
        tries += 1
        if touching and len(centres) % 2 == 1 and len(centres) // 2 < touching:
            # place right next to the previous cell: the two blobs touch / overlap a bit
            px, py = centres[-1]
            ang = rng.uniform(0, 2 * np.pi)
            c = (int(px + 1.75 * r * np.cos(ang)), int(py + 1.75 * r * np.sin(ang)))
            others = centres[:-1]
        else:
            c = (int(rng.integers(r + 4, size - r - 4)), int(rng.integers(r + 4, size - r - 4)))
            others = centres
        if not (r + 2 <= c[0] <= size - r - 2 and r + 2 <= c[1] <= size - r - 2):
            continue
        if any((c[0] - x) ** 2 + (c[1] - y) ** 2 < (2 * r + 6) ** 2 for x, y in others):
            continue
        centres.append(c)
    boxes = []
    for i, (x, y) in enumerate(centres):
        cv2.circle(img, (x, y), r, CELL, -1)
        cv2.circle(img, (x, y), r // 3, (195, 175, 220), -1)  # pale centre (biconcave disc)
        infected = rng.random() < infected_frac
        if infected:
            dx, dy = (int(v) for v in rng.integers(-r // 2, r // 2, 2))
            cv2.circle(img, (x + dx, y + dy), 4, PARASITE, -1)
        boxes.append((x - r, y - r, x + r, y + r, infected))
    noise = rng.normal(0, 3, img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img, boxes


def _cell_crop(seed: int, infected: bool, size: int = 64) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), np.uint8)
    r = int(rng.integers(22, 28))
    c = size // 2
    cv2.circle(img, (c, c), r, CELL, -1)
    if infected:
        dx, dy = (int(v) for v in rng.integers(-r // 2, r // 2, 2))
        cv2.circle(img, (c + dx, c + dy), int(rng.integers(3, 6)), PARASITE, -1)
    noise = rng.normal(0, 4, img.shape)
    out = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    out[img.sum(2) == 0] = 0
    return out


# ------------------------------------------------------------------ features


def test_feature_vector_shape_and_finite():
    f = extract(_cell_crop(0, True))
    assert f.shape == (len(FEATURE_NAMES),)
    assert np.all(np.isfinite(f))


def test_dark_spot_features_separate_infected_cells():
    dark = FEATURE_NAMES.index("dark_frac_2sd")
    healthy = np.mean([extract(_cell_crop(i, False))[dark] for i in range(10)])
    sick = np.mean([extract(_cell_crop(i, True))[dark] for i in range(10)])
    assert sick > healthy


def test_glcm_uniform_image():
    q = np.full((20, 20), 5, np.int32)
    contrast, _, homogeneity, energy, _, entropy = _glcm_props(_glcm(q, np.ones((20, 20), bool), 16))
    assert contrast == 0 and homogeneity == 1 and energy == 1 and entropy == 0


def test_cell_mask_ignores_black_background():
    crop = _cell_crop(1, False)
    m = cell_mask(crop)
    assert 0.3 < m.mean() < 0.8  # the circle, not the whole square
    assert not m[0, 0]


# --------------------------------------------------------------- segmentation


def test_segmentation_counts_cells_and_splits_touching_ones():
    errors = []
    for seed in range(4):
        img, boxes = _smear(seed)
        seg = segment_cells(img)
        errors.append(abs(seg.count - len(boxes)))
    # without watershed the 3 touching pairs would merge (error >= 3 on every image)
    assert np.mean(errors) <= 1.0, errors


def test_h_maxima_gives_one_seed_per_dome():
    """A single round or oval cell has one seed, whatever its size, even when several
    unconnected pixels share the highest distance. Two touching cells have two."""
    from dsip.segment import h_maxima

    def seeds(mask, h):
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        return cv2.connectedComponents(h_maxima(dist, h * float(dist.max())).astype(np.uint8), connectivity=8)[0] - 1

    for a in range(15, 70, 2):
        for b in (a, a + 1, int(a * 1.15)):
            m = np.zeros((200, 200), np.uint8)
            cv2.ellipse(m, (100, 100), (a, b), 20, 0, 360, 255, -1)
            assert seeds(m, 0.1) == 1, (a, b)
    two = np.zeros((200, 300), np.uint8)
    cv2.circle(two, (100, 100), 45, 255, -1)
    cv2.circle(two, (178, 100), 45, 255, -1)
    assert seeds(two, 0.1) == 2


def test_segmentation_steps_and_figure(tmp_path):
    from dsip.segment import save_figure

    img, _ = _smear(7)
    seg = segment_cells(img, keep_steps=True)
    assert {"1. input", "3. Otsu + morphology", "6. watershed"} <= set(seg.steps)
    assert save_figure(seg, tmp_path / "fig.png").exists()


# ------------------------------------------------------------------- BBBC041


def _fake_bbbc041(root: Path, n_train: int = 10, n_test: int = 4) -> None:
    """Write a folder laid out like the real BBBC041 download."""
    (root / "images").mkdir(parents=True)
    for split, n, offset in (("training", n_train, 0), ("test", n_test, 1000)):
        entries = []
        for i in range(n):
            img, boxes = _smear(offset + i, infected_frac=0.35)
            name = f"{split}_{i:03d}.png"
            cv2.imwrite(str(root / "images" / name), img)
            objects = [
                {
                    "bounding_box": {"minimum": {"r": y1, "c": x1}, "maximum": {"r": y2, "c": x2}},
                    "category": "trophozoite" if inf else "red blood cell",
                }
                for x1, y1, x2, y2, inf in boxes
            ]
            if i == 0:
                objects.append({"bounding_box": {"minimum": {"r": 1, "c": 1}, "maximum": {"r": 9, "c": 9}}, "category": "difficult"})
            entries.append({"image": {"pathname": f"/images/{name}", "shape": {"r": img.shape[0], "c": img.shape[1], "channels": 3}}, "objects": objects})
        (root / f"{split}.json").write_text(json.dumps(entries))


def test_convert_bbbc041(tmp_path):
    from dsip.bbbc041 import convert

    _fake_bbbc041(tmp_path / "malaria")
    out = tmp_path / "yolo"
    summary = convert(tmp_path / "malaria", out)
    assert summary["images"] == {"valid": 2, "train": 8, "test": 4}
    names = yaml.safe_load((out / "data.yaml").read_text())["names"]
    assert names == {0: "rbc", 1: "wbc", 2: "parasitized"}

    label = next((out / "train" / "labels").glob("*.txt")).read_text().split()
    assert len(label) % 5 == 0 and all(0 <= float(v) <= 1 for v in label[1::5] + label[2::5])

    rows = list(csv.DictReader(open(out / "ground_truth.csv")))
    assert len(rows) == 14
    r = rows[0]
    assert float(r["parasitaemia"]) == 100 * int(r["infected"]) / int(r["rbc_total"])

    # crops only from train smears, never from valid/test smears (no leakage into
    # `dsip parasitaemia --split valid|test`)
    cells = tmp_path / "bbbc041_cells"  # default: next to the detector folder, never inside it
    crop_ids = {p.name for p in cells.iterdir()}
    train_ids = {p.stem for p in (out / "train" / "images").iterdir()}
    assert crop_ids and crop_ids <= train_ids
    crop = cv2.imread(str(next(cells.rglob("*.png"))))
    assert crop[0, 0].sum() == 0  # background blacked out, like the NIH cell images


def test_convert_refuses_overlapping_folders_before_deleting(tmp_path):
    """--overwrite deletes its output folders, so a bad path must be refused first."""
    from dsip.bbbc041 import convert

    src, out = tmp_path / "malaria", tmp_path / "yolo"
    _fake_bbbc041(src, n_train=2, n_test=1)
    convert(src, out)
    before = sorted(p for p in tmp_path.rglob("*") if p.is_file())
    for bad in ({"cells_out": out / "cells"}, {"cells_out": out}, {"cells_out": src}, {"cells_out": tmp_path}):
        with pytest.raises(ValueError, match="overlap"):
            convert(src, out, overwrite=True, **bad)
    with pytest.raises(ValueError, match="overlap"):
        convert(src, tmp_path, cells_out=tmp_path.parent / "elsewhere", overwrite=True)
    assert sorted(p for p in tmp_path.rglob("*") if p.is_file()) == before


def test_detector_data_keeps_official_split_and_excludes_single_cells(tmp_path, monkeypatch):
    """`dsip prepare` must use exactly the converted smears, in their official splits. The
    single-cell crops must not be picked up as extra (unlabelled) smears."""
    monkeypatch.chdir(tmp_path)
    from dsip.bbbc041 import convert
    from dsip.config import load_config
    from dsip.prepare import prepare

    _fake_bbbc041(tmp_path / "malaria")
    out = tmp_path / "yolo"
    convert(tmp_path / "malaria", out)
    cfg = load_config(Path(__file__).parent.parent / "configs" / "malaria_detection.yaml", source=str(out))
    prepare(cfg, workers=2)

    for converted, prepared in (("train", "train"), ("valid", "val"), ("test", "test")):
        want = sorted(p.read_text() for p in (out / converted / "labels").glob("*.txt"))
        got = sorted(p.read_text() for p in (cfg.output / "labels" / prepared).glob("*.txt"))
        assert len(got) == len(want), f"{prepared}: {len(got)} images, expected {len(want)}"
        assert got == want, f"{prepared}: not the same smears as the official split"


def test_prepare_refuses_partly_split_detection_data(tmp_path, monkeypatch):
    """Images outside train/valid/test must raise, not silently reshuffle everything."""
    monkeypatch.chdir(tmp_path)
    from dsip.prepare import prepare

    for i, sub in enumerate(("train/images", "valid/images", "test/images", "extra")):
        save_image(tmp_path / "raw" / sub / f"s{i}.png", _smear(i)[0])
    cfg = from_dict({"name": "mixed", "task": "detect", "data": {"source": "raw", "classes": ["rbc"]}})
    with pytest.raises(ValueError, match="extra"):
        prepare(cfg, workers=2)
    assert not cfg.output.exists()


# ------------------------------------------------ classical classifier + parasitaemia


def test_classical_classifier_and_parasitaemia(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from dsip.bbbc041 import convert

    _fake_bbbc041(tmp_path / "malaria", n_train=24, n_test=5)
    convert(tmp_path / "malaria", "data/raw/bbbc041_yolo")
    cfg = from_dict(
        {
            "name": "toy_cells",
            "task": "classify",
            "data": {"source": "data/raw/bbbc041_cells", "group_level": 1, "split": {"val": 0.2, "test": 0.2}, "balance": "undersample"},
            "positive_class": "parasitized",
            "preprocess": [{"resize": {"size": 64}}],
        }
    )
    from dsip.prepare import prepare

    prepare(cfg, workers=2)

    from dsip.classical import ClassicalModel, train_classical

    run_dirs = train_classical(cfg, workers=2)
    assert {p.name.split("_")[1] for p in run_dirs} == {"svm", "rf"}
    for rd in run_dirs:
        m = json.loads((rd / "eval_test" / "metrics.json").read_text())
        assert m["method"].startswith("classical_")
        assert m["roc_auc"] > 0.9, m["roc_auc"]
        assert "sensitivity" in m["at_threshold"]
        assert m["threshold_source"] == "best F1 on val" and m["n_train"] > 0
        assert ClassicalModel(rd).threshold == m["at_threshold"]["threshold"]
    assert (run_dirs[1] / "eval_test" / "feature_importance.png").exists()

    # dsip compare picks up the classical runs
    from dsip.cli import compare

    rows = compare("runs")
    assert len(rows) == 2

    from dsip.parasitaemia import run

    # Limits from five synthetic datasets: the SVM was 4-16 points off, the RF 0-7. Calling no
    # cell infected would be about 35 points off, so both limits still mean something.
    for kind, limit in (("svm", 20), ("rf", 10)):
        rd = next(p for p in run_dirs if p.name.startswith(f"classical_{kind}_"))
        out = Path("runs/par") / kind
        s = run("data/raw/bbbc041_yolo", classical=rd, out=out)["classical"]
        assert s["parasitaemia_MAE_points"] < limit, (kind, s)
        assert s["cell_localisation_IoU50"]["f1"] > 0.8, (kind, s)
        assert (out / "parasitaemia_scatter.png").exists()
        assert len(list(out.glob("*_classical.png"))) == 5


def test_best_threshold_fits_the_real_mix_of_cells():
    from dsip.classical import best_threshold

    rng = np.random.default_rng(0)
    y = np.r_[np.ones(30, bool), np.zeros(970, bool)]  # 3% infected
    scores = np.r_[rng.normal(0.8, 0.1, 30), rng.normal(0.25, 0.15, 970)].clip(0, 1)
    t = best_threshold(y, scores)
    called = scores >= t
    assert t > 0.5 and called.sum() < (scores >= 0.5).sum()
    assert abs(int(called.sum()) - 30) < abs(int((scores >= 0.5).sum()) - 30)  # count is closer to the truth
    assert best_threshold(np.zeros(5, bool), np.ones(5)) == 0.5
    assert best_threshold(np.array([], bool), np.array([])) == 0.5


def test_match_count():
    from dsip.parasitaemia import match_count

    gt = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], float)
    pred = np.array([[1, 1, 10, 10], [50, 50, 60, 60], [0, 0, 9, 9]], float)
    assert match_count(pred, gt) == 1  # one-to-one: two preds overlap the same gt box
