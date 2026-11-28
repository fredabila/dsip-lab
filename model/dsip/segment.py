"""Classical segmentation of blood smear images: find and count every cell.

Pipeline (each step is kept so it can be shown in the report):

1. **Foreground signal.** Cells absorb more light than the background, so ``255 - green``
   (or the HSV saturation) is high on cells and low on the background.
2. **Gaussian blur + Otsu threshold.** Otsu picks the threshold that best separates the
   two intensity populations (cells vs background) from the histogram.
3. **Morphology.** Opening removes specks; filling holes closes the pale centre of red
   blood cells.
4. **Distance transform.** Each cell pixel gets its distance to the background. Touching
   cells form two "hills" joined by a saddle.
5. **Markers.** Local maxima of the distance map (one per cell) become seeds.
6. **Watershed.** Floods outward from the seeds and builds walls where floods meet,
   splitting touching cells.

``dsip segment image.png`` saves a step-by-step figure and prints the cell count.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

SIGNALS = ("green", "saturation")


@dataclass
class Cell:
    id: int
    x1: int
    y1: int
    x2: int
    y2: int
    area: int
    mask: np.ndarray  # bool, shape (y2 - y1, x2 - x1)

    def crop(self, img: np.ndarray, black_background: bool = True) -> np.ndarray:
        c = img[self.y1 : self.y2, self.x1 : self.x2].copy()
        if black_background:
            c[~self.mask] = 0
        return c


@dataclass
class Segmentation:
    cells: list[Cell]
    labels: np.ndarray  # int32 label image, 0 = background
    typical_area: float
    steps: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def count(self) -> int:
        return len(self.cells)


def foreground_signal(img: np.ndarray, signal: str = "green") -> np.ndarray:
    """A uint8 image that is bright on cells and dark on the (bright) slide background."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if signal == "green":
        return 255 - img[:, :, 1]
    if signal == "saturation":
        return cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 1]
    raise ValueError(f"signal must be one of {SIGNALS}")


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def foreground_mask(img: np.ndarray, signal: str = "green", blur: int = 5, open_iter: int = 2) -> np.ndarray:
    """Otsu threshold + morphological clean-up + hole filling. Returns a 0/255 mask."""
    sig = foreground_signal(img, signal)
    if blur > 1:
        sig = cv2.GaussianBlur(sig, (blur | 1, blur | 1), 0)
    _, mask = cv2.threshold(sig, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    if open_iter:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=open_iter)
    return _fill_holes(mask)


def _typical_area(mask: np.ndarray) -> float:
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    areas = areas[areas >= 30]
    # the median component is usually a single, unclumped cell
    return float(np.median(areas)) if len(areas) else 0.0


def flood_watershed(relief: np.ndarray, markers: np.ndarray, region: np.ndarray, levels: int = 48) -> np.ndarray:
    """Marker-controlled watershed by immersion.

    The water level rises step by step through ``relief``. At each level, every labelled
    basin grows one pixel at a time (a 3x3 dilation) into unlabelled pixels that are already
    under water, until nothing changes. Floods from two seeds therefore meet on the ridge
    between them. Pixels outside ``region`` are never labelled.
    """
    relief = relief.astype(np.float32)
    lo, hi = float(relief[region].min()) if region.any() else 0.0, float(relief.max())
    step = (hi - lo) / levels if hi > lo else 1.0
    labels = np.where(region, markers, 0).astype(np.float32)  # float32 for cv2.dilate
    kernel = np.ones((3, 3), np.uint8)
    for k in range(1, levels + 1):
        under = region & (relief <= lo + k * step) if k < levels else region
        while True:
            grown = cv2.dilate(labels, kernel)
            new = under & (labels == 0) & (grown > 0)
            if not new.any():
                break
            labels[new] = grown[new]
    return labels.astype(np.int32)


def segment_cells(
    img: np.ndarray,
    signal: str = "green",
    blur: int = 5,
    open_iter: int = 2,
    min_area: float | None = None,
    min_distance: int | None = None,
    peak_ratio: float = 0.4,
    keep_steps: bool = False,
) -> Segmentation:
    """Segment and count cells in a blood smear image (BGR uint8).

    min_area      drop objects smaller than this (pixels); default 20% of a typical cell
    min_distance  window (pixels) for finding one distance-map peak per cell; default
                  ~ the radius of a typical cell. Lower it if touching cells stay merged,
                  raise it if single cells get split.
    peak_ratio    a peak must be at least this fraction of a typical cell radius from the
                  background (ignores peaks in thin bridges between cells)
    """
    from scipy import ndimage

    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    steps: dict[str, np.ndarray] = {}
    if keep_steps:
        steps["1. input"] = img
        steps["2. foreground signal"] = foreground_signal(img, signal)

    mask = foreground_mask(img, signal, blur, open_iter)
    typical = _typical_area(mask)
    radius = max(2.0, np.sqrt(typical / np.pi)) if typical else 10.0
    if min_area is None:
        min_area = 0.2 * typical
    if min_distance is None:
        min_distance = max(3, int(radius))

    # remove specks smaller than min_area
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    small = np.where(stats[:, cv2.CC_STAT_AREA] < min_area)[0]
    small = small[small > 0]
    if len(small):
        mask[np.isin(lab, small)] = 0
    if keep_steps:
        steps["3. Otsu + morphology"] = mask.copy()

    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    if keep_steps:
        steps["4. distance transform"] = dist

    # markers: local maxima of the distance map, one per cell
    k = 2 * min_distance + 1
    local_max = cv2.dilate(dist, np.ones((k, k), np.uint8))  # square window: much faster than a disc
    peaks = ((dist >= local_max) & (dist >= peak_ratio * radius) & (mask > 0)).astype(np.uint8)
    n_markers, markers = cv2.connectedComponents(peaks, connectivity=8)

    # make sure every blob has at least one marker (small cells next to big ones)
    n_blobs, blobs = cv2.connectedComponents(mask, connectivity=8)
    has_marker = np.zeros(n_blobs, bool)
    has_marker[np.unique(blobs[markers > 0])] = True
    missing = [int(b) for b in np.where(~has_marker)[0] if b > 0]
    if missing:
        for b, (yy, xx) in zip(missing, ndimage.maximum_position(dist, blobs, missing)):
            markers[yy, xx] = n_markers
            n_markers += 1
    if keep_steps:
        steps["5. markers"] = markers.copy()

    # watershed on the inverted distance map: each cell centre is a basin and the "neck"
    # between two touching cells is a ridge, so floods from neighbouring seeds meet there.
    labels = flood_watershed(dist.max() - dist, markers, mask > 0)

    cells: list[Cell] = []
    for i, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        m = labels[sl] == i
        area = int(m.sum())
        if area < min_area:
            labels[sl][m] = 0
            continue
        cells.append(Cell(len(cells) + 1, sl[1].start, sl[0].start, sl[1].stop, sl[0].stop, area, m))
    if keep_steps:
        steps["6. watershed"] = labels
    return Segmentation(cells=cells, labels=labels, typical_area=typical, steps=steps)


def draw_cells(img: np.ndarray, seg: Segmentation, colors: dict[int, tuple[int, int, int]] | None = None) -> np.ndarray:
    """Outline every segmented cell; ``colors`` maps cell id -> BGR (default green)."""
    out = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    thick = max(1, round(max(out.shape[:2]) / 600))
    for c in seg.cells:
        m = c.mask.astype(np.uint8)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=(c.x1, c.y1))
        cv2.drawContours(out, contours, -1, (colors or {}).get(c.id, (0, 200, 0)), thick)
    return out


def _random_label_colors(labels: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(0)
    lut = rng.integers(60, 255, (int(labels.max()) + 1, 3), dtype=np.uint8)
    lut[0] = 0
    return lut[labels]


def save_figure(seg: Segmentation, path: str | Path, title: str = "") -> Path:
    """Step-by-step segmentation figure for the report (needs keep_steps=True)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not seg.steps:
        raise ValueError("Run segment_cells(..., keep_steps=True) to save a figure")
    panels = list(seg.steps.items())
    img = seg.steps["1. input"]
    panels.append((f"7. result: {seg.count} cells", draw_cells(img, seg)))
    cols = 4
    rows = -(-len(panels) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.4 * rows))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (name, im) in zip(axes.ravel(), panels):
        if name.startswith(("5.", "6.")):
            im = _random_label_colors(im)
            if name.startswith("5."):
                im = cv2.dilate(im, np.ones((5, 5), np.uint8))
        if im.ndim == 3:
            ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        else:
            ax.imshow(im, cmap="magma" if name.startswith("4.") else "gray")
        ax.set_title(name, fontsize=10)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def segment_files(
    inputs: list[str], out_dir: str | Path = "figures/segmentation", preprocess: list | None = None, **kwargs
) -> list[dict]:
    """CLI helper: segment images, save a figure per image and a counts CSV."""
    import csv

    from dsip.predict import _gather
    from dsip.preprocess import Pipeline, load_image

    pipeline = Pipeline(preprocess or [])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in _gather(inputs):
        img = pipeline(load_image(f))
        seg = segment_cells(img, keep_steps=True, **kwargs)
        fig = save_figure(seg, out / f"{f.stem}_segmentation.png", title=f.name)
        rows.append({"file": str(f), "cells": seg.count, "typical_cell_area_px": round(seg.typical_area, 1)})
        print(f"{f.name}: {seg.count} cells  -> {fig}")
    if rows:
        with open(out / "counts.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return rows
