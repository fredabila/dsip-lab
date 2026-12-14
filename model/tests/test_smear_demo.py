"""Tests for the whole-smear web demo (synthetic smears, stand-in models)."""

from __future__ import annotations

import csv

import numpy as np
import pytest
from test_classical import _smear

from dsip.preprocess import save_image
from dsip.smear_demo import analyse, build, infected_order, load_samples, overlay, result_html, suspects_html


class FakeClassifier:
    """Scores 0.9 for the first two cells and 0.1 for the rest."""

    def cell_crops(self, smear, cells):
        return [c.crop(smear) for c in cells]

    def positive_scores(self, crops):
        return np.array([0.9, 0.8] + [0.1] * len(crops))[: len(crops)]


class FakeDetector:
    def preprocess(self, img):
        return img

    def detect(self, img):
        return [{"class": c} for c in ("rbc", "rbc", "rbc", "parasitized", "wbc")], img


def test_result_counts_threshold_and_comparison():
    img, boxes = _smear(3)
    a = analyse(img, FakeClassifier(), FakeDetector(), {"infected": "5", "rbc_total": "14"})
    assert a.seg.count == len(boxes) and len(a.steps) == 7
    assert len(infected_order(a, 0.5)) == 2 and len(infected_order(a, 0.85)) == 1 and not infected_order(a, 0.95)
    page = result_html(a, 0.5, "Random Forest", note="<b>Trial</b> model")
    assert f"2 of {len(boxes)} cells look infected" in page
    assert "Expert count" in page and "35.7%" in page  # 5 / 14
    assert "<td>1</td><td>4</td><td>25.0%</td>" in page  # detector: white cells aren't red cells
    assert "&lt;b&gt;Trial" in page  # text is escaped
    assert f"1 of {len(boxes)} cells looks infected" in result_html(a, 0.85, "SVM")
    a.truth = {"infected": "5", "rbc_total": "14", "split": "test"}
    assert "Expert count (test smear, looks different)" in result_html(a, 0.5, "SVM")
    assert suspects_html(a, 0.5).count("<figure>") == 2 and "No cell" in suspects_html(a, 0.95)
    assert overlay(a, 0.5).shape == img.shape and not np.array_equal(overlay(a, 0.5), overlay(a, 0.95))


def test_blank_image_and_large_upload():
    blank = analyse(np.full((200, 200, 3), 230, np.uint8), FakeClassifier())
    assert "No cells found" in result_html(blank, 0.5, "SVM") and overlay(blank, 0.5).shape == (200, 200, 3)
    assert max(analyse(np.full((100, 4000, 3), 230, np.uint8), FakeClassifier()).image.shape) == 2400


def test_samples_open_on_the_most_infected(tmp_path):
    for n in ("a", "b", "c"):
        save_image(tmp_path / f"{n}.png", _smear(1)[0])
    with open(tmp_path / "ground_truth.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["image", "infected", "rbc_total"])
        w.writeheader()
        w.writerows([{"image": "a", "infected": 0, "rbc_total": 9}, {"image": "b", "infected": 12, "rbc_total": 20}])
    assert [p.stem for p, _ in load_samples(tmp_path)] == ["b", "a", "c"]
    assert load_samples(None) == []
    with pytest.raises(FileNotFoundError):
        load_samples(tmp_path / "missing")


def test_page_builds(tmp_path):
    pytest.importorskip("gradio")
    save_image(tmp_path / "a.png", _smear(1)[0])
    page = build(FakeClassifier(), FakeDetector(), load_samples(tmp_path), method="SVM")
    assert page.fns  # event handlers are wired
