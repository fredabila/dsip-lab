"""Smear colour normalisation and colour augmentation (dsip.stain)."""

from __future__ import annotations

import json

import cv2
import numpy as np
from test_classical import _cell_crop, _fake_bbbc041, _smear

from dsip.config import from_dict
from dsip.preprocess import save_image
from dsip.segment import foreground_mask, segment_cells
from dsip.stain import TRAIN_TARGET, colour_jitter, normalise_smear


def _fade(img: np.ndarray) -> np.ndarray:
    """Make a smear look like the BBBC041 test smears: grey background, low contrast, little colour."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] = 128 + (lab[..., 0] - 128) * 0.3
    lab[..., 1:] = 128 + (lab[..., 1:] - 128) * 0.2
    return cv2.cvtColor(lab.clip(0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def _stats(img: np.ndarray, fg: np.ndarray) -> dict:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    return {
        "bg_L": float(np.median(lab[..., 0][~fg])),
        "cell_L": float(np.median(lab[..., 0][fg])),
        "cell_a": float(np.median(lab[..., 1][fg])),
        "cell_b": float(np.median(lab[..., 2][fg])),
    }


def test_normalise_restores_a_faded_smear():
    img, _ = _smear(0)
    faded = _fade(img)
    fg = foreground_mask(img) > 0
    before, after = _stats(faded, fg), _stats(normalise_smear(faded), fg)
    assert before["bg_L"] - before["cell_L"] < 40  # the fade really removed the contrast
    assert abs(after["bg_L"] - TRAIN_TARGET["bg_L"]) < 8
    assert abs(after["cell_L"] - TRAIN_TARGET["cell_L"]) < 12
    # the cells' colour moves onto the training cells' colour
    def gap(s):
        return np.hypot(s["cell_a"] - TRAIN_TARGET["cell_a"], s["cell_b"] - TRAIN_TARGET["cell_b"])

    assert gap(after) < 0.5 * gap(before), (before, after)


def test_parasites_stay_darker_than_the_cell():
    img, boxes = _smear(3, infected_frac=1.0, touching=0)
    out = normalise_smear(_fade(img))
    L = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    for x1, y1, x2, y2, _ in boxes:
        cell = L[y1:y2, x1:x2]
        assert cell.min() < np.median(cell) - 20  # the dark chromatin dot is still there


def test_normalising_twice_changes_little():
    once = normalise_smear(_fade(_smear(1)[0]))
    twice = normalise_smear(once)
    assert np.abs(once.astype(int) - twice.astype(int)).mean() < 6


def test_blank_image_is_returned_unchanged():
    blank = np.full((64, 64, 3), 200, np.uint8)
    assert np.array_equal(normalise_smear(blank), blank)


def test_colour_jitter_keeps_background_black_and_is_repeatable():
    crop = _cell_crop(0, infected=True)
    a = colour_jitter(crop, np.random.default_rng(7))
    b = colour_jitter(crop, np.random.default_rng(7))
    assert np.array_equal(a, b)
    assert a.shape == crop.shape
    assert (a[crop.max(2) == 0] == 0).all()
    assert not np.array_equal(a, crop)


def test_model_cuts_cells_from_the_normalised_smear():
    from dsip.classical import ClassicalModel

    faded = _fade(_smear(2)[0])
    seg = segment_cells(faded)
    clf = ClassicalModel.__new__(ClassicalModel)  # only cell_crops is used here
    clf.smear_normalise = False
    plain = clf.cell_crops(faded, seg.cells)
    clf.smear_normalise = True
    normed = clf.cell_crops(faded, seg.cells)
    ref = normalise_smear(faded)
    assert len(normed) == seg.count > 0
    assert all(np.array_equal(n, c.crop(ref)) for n, c in zip(normed, seg.cells))
    assert all(np.array_equal(p, c.crop(faded)) for p, c in zip(plain, seg.cells))


def test_config_reads_the_new_keys():
    cfg = from_dict({"name": "x", "smear_normalise": True, "classical": {"colour_augment": 2}})
    assert cfg.smear_normalise and cfg.classical["colour_augment"] == 2
    cfg = from_dict({"name": "x"})
    assert not cfg.smear_normalise and cfg.classical == {}


def test_convert_can_cut_crops_from_normalised_smears(tmp_path):
    from dsip.bbbc041 import convert

    _fake_bbbc041(tmp_path / "malaria")
    plain = convert(tmp_path / "malaria", tmp_path / "yolo", cells_out=tmp_path / "cells")
    norm = convert(tmp_path / "malaria", tmp_path / "yolo_n", cells_out=tmp_path / "cells_n", normalise=True)
    assert norm["cell_crops"] == plain["cell_crops"] and norm["cell_crops_normalised"]
    assert not plain["cell_crops_normalised"]
    a = next((tmp_path / "cells").rglob("*.png"))
    b = tmp_path / "cells_n" / a.relative_to(tmp_path / "cells")
    assert not np.array_equal(cv2.imread(str(a)), cv2.imread(str(b)))
    # the detector images are never changed
    img = next((tmp_path / "yolo" / "train" / "images").iterdir())
    assert img.read_bytes() == (tmp_path / "yolo_n" / "train" / "images" / img.name).read_bytes()


def test_colour_augment_adds_jittered_training_cells(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for smear in range(10):
        for i in range(8):
            infected = i < 4
            d = tmp_path / "cells" / f"s{smear}" / ("parasitized" if infected else "uninfected")
            save_image(d / f"{smear}_{i}.png", _cell_crop(100 * smear + i, infected))
    raw = {
        "name": "toy_jitter",
        "data": {"source": "cells", "group_level": 1, "split": {"val": 0.2, "test": 0.2}},
        "positive_class": "parasitized",
        "smear_normalise": True,
        "classical": {"colour_augment": 2},
        "preprocess": [{"resize": {"size": 64}}],
    }
    from dsip.classical import ClassicalModel, train_classical
    from dsip.prepare import prepare

    cfg = from_dict(raw)
    prepare(cfg, workers=2)
    n_train = sum(1 for _ in (cfg.output / "train").rglob("*.png"))
    (rd,) = train_classical(cfg, models=("rf",), workers=2)
    m = json.loads((rd / "eval_test" / "metrics.json").read_text())
    assert m["n_train"] == 3 * n_train and m["colour_augment"] == 2 and m["smear_normalise"]
    assert ClassicalModel(rd).smear_normalise
