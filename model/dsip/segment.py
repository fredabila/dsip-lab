"""Classical segmentation of blood smear images: find and count every cell.

Pipeline (each step is kept so it can be shown in the report):

1. **Foreground signal.** Cells absorb more light than the background, so ``255 - green``
   (or the HSV saturation) is high on cells and low on the background.
   **Illumination correction (white top-hat):** microscope images are often darker at the
   edges (vignetting). A morphological opening with a window much larger than a cell
   removes the cells and leaves only the slowly varying background, which we subtract.
2. **Gaussian blur + Otsu threshold.** Otsu picks the threshold that best separates the
   two intensity populations (cells vs background) from the histogram.
3. **Morphology.** Opening removes specks; filling holes closes the pale centre of red
   blood cells.
4. **Distance transform.** Each cell pixel gets its distance to the background. Touching
   cells form two "hills" joined by a saddle.
5. **Markers (h-maxima).** Peaks of the distance map become seeds, but only peaks that
   rise at least ``h`` above the saddle joining them to a neighbouring peak. Two touching
   cells have a deep dip between their centres; one lumpy cell does not, so it keeps a
   single seed.
6. **Watershed.** Floods outward from the seeds and builds walls where floods meet,
   splitting touching cells.
7. **Clear border.** Cells cut off by the image edge are dropped: they can't be measured.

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


def foreground_signal(img: np.ndarray, signal: str = "green", flatten: bool = False) -> np.ndarray:
    """A uint8 image that is bright on cells and dark on the (bright) slide background.

    flatten=True removes uneven illumination with a white top-hat (signal minus its
    morphological opening by a window ~1/4 of the image, much larger than a cell)."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if signal == "green":
        sig = 255 - img[:, :, 1]
    elif signal == "saturation":
        sig = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 1]
    else:
        raise ValueError(f"signal must be one of {SIGNALS}")
    if flatten:
        k = max(31, min(sig.shape[:2]) // 4) | 1
        background = cv2.morphologyEx(sig, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
        background = cv2.GaussianBlur(background, (0, 0), k / 4)  # smooth the blocky estimate
        sig = cv2.subtract(sig, background)
    return sig


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def foreground_mask(
    img: np.ndarray, signal: str = "green", blur: int = 5, open_iter: int = 2, flatten: bool = False
) -> np.ndarray:
    """Otsu threshold + morphological clean-up + hole filling. Returns a 0/255 mask."""
    sig = foreground_signal(img, signal, flatten)
    if blur > 1:
        sig = cv2.GaussianBlur(sig, (blur | 1, blur | 1), 0)
    _, mask = cv2.threshold(sig, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    if open_iter:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=open_iter)
    return _fill_holes(mask)


def _typical_radius(mask: np.ndarray, dist: np.ndarray) -> float:
    """Typical cell radius in pixels.

    Read from the peaks of the distance transform: the centre of a cell is about one radius
    from the background whether the cell is isolated or part of a clump, so (unlike blob
    areas) this still works on dense smears where most cells touch."""
    peaks = (dist >= cv2.dilate(dist, np.ones((7, 7), np.uint8))) & (dist >= 3) & (mask > 0)
    values = dist[peaks]
    if len(values) == 0:
        return 0.0
    # specks and debris give small peaks; real cells give the upper part of the distribution
    return float(np.percentile(values, 75))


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


def h_maxima(dist: np.ndarray, h: float) -> np.ndarray:
    """Seeds = the "domes" of ``dist`` that are at least ``h`` high, as a mask.

    Morphological reconstruction by dilation of (dist - h) under dist cuts the top ``h`` off
    every peak, so dist - reconstruction is 0 except on the domes. A dome counts if it
    reaches the full height h somewhere; lower ones belong to a neighbouring peak. The whole
    dome is one seed: its highest pixels alone would not do, because a round cell often has
    several equally high pixels that don't touch, which would split it."""
    marker = np.maximum(dist - h, 0).astype(np.float32)
    kernel = np.ones((3, 3), np.uint8)
    while True:
        grown = np.minimum(cv2.dilate(marker, kernel), dist)
        if np.array_equal(grown, marker):
            break
        marker = grown
    height = dist - marker
    _, domes = cv2.connectedComponents((height > 1e-3).astype(np.uint8), connectivity=8)
    tall = np.unique(domes[(height >= h - 1e-3) & (dist > 0)])
    return np.isin(domes, tall[tall > 0])


def segment_cells(
    img: np.ndarray,
    signal: str = "green",
    blur: int = 5,
    open_iter: int = 2,
    flatten: bool = True,
    min_area: float | None = None,
    split_depth: float = 0.1,
    clear_border: bool = True,
    keep_steps: bool = False,
) -> Segmentation:
    """Segment and count cells in a blood smear image (BGR uint8).

    min_area      drop objects smaller than this (pixels); default 20% of a typical cell
    split_depth   h for the h-maxima seeds, as a fraction of a typical cell radius. Lower
                  it if touching cells stay merged, raise it if single cells get split.
    clear_border  drop cells that touch the image edge
    flatten       correct uneven illumination (white top-hat) before thresholding
    """
    from scipy import ndimage

    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    steps: dict[str, np.ndarray] = {}
    if keep_steps:
        steps["1. input"] = img
        steps["2. foreground signal" + (" (top-hat)" if flatten else "")] = foreground_signal(img, signal, flatten)

    mask = foreground_mask(img, signal, blur, open_iter, flatten)
    radius = _typical_radius(mask, cv2.distanceTransform(mask, cv2.DIST_L2, 5)) or 10.0
    typical = float(np.pi * radius**2)
    if min_area is None:
        min_area = 0.2 * typical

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

    # markers: h-maxima of the distance map, one per cell
    peaks = (h_maxima(dist, split_depth * radius) & (mask > 0)).astype(np.uint8)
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
    # Only clumps (blobs with 2+ seeds) need flooding; a blob with one seed is one cell.
    seeds_per_blob = np.bincount(blobs[markers > 0], minlength=n_blobs)
    single = np.zeros(n_blobs, np.int32)
    ys, xs = np.nonzero(markers)
    for b, lab in zip(blobs[ys, xs], markers[ys, xs]):
        if seeds_per_blob[b] == 1:
            single[b] = lab
    single[0] = 0
    labels = single[blobs]
    relief = dist.max() - dist
    for b, sl in enumerate(ndimage.find_objects(blobs), start=1):
        if sl is None or seeds_per_blob[b] < 2:
            continue
        region = blobs[sl] == b
        flooded = flood_watershed(relief[sl], np.where(region, markers[sl], 0), region)
        labels[sl][region] = flooded[region]

    h, w = labels.shape
    cells: list[Cell] = []
    for i, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        m = labels[sl] == i
        area = int(m.sum())
        on_border = sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == h or sl[1].stop == w
        if area < min_area or (clear_border and on_border):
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


def step_images(seg: Segmentation) -> list[tuple[str, np.ndarray]]:
    """Every pipeline step as (name, RGB image), ending with the outlined cells.
    Needs segment_cells(..., keep_steps=True)."""
    if not seg.steps:
        raise ValueError("Run segment_cells(..., keep_steps=True) to show the steps")
    img = seg.steps["1. input"]
    panels: list[tuple[str, np.ndarray]] = []
    for name, im in [*seg.steps.items(), (f"7. result: {seg.count} cells", draw_cells(img, seg))]:
        if name.startswith("4."):
            scaled = cv2.normalize(im, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            im = cv2.applyColorMap(scaled, cv2.COLORMAP_MAGMA)
        elif name.startswith(("5.", "6.")):
            im = _random_label_colors(im)
            if name.startswith("5."):
                k = max(5, round(max(im.shape[:2]) / 110))  # seeds are tiny: enlarge them to be visible
                im = cv2.dilate(im, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        panels.append((name, cv2.cvtColor(im, cv2.COLOR_GRAY2RGB if im.ndim == 2 else cv2.COLOR_BGR2RGB)))
    return panels


def save_figure(seg: Segmentation, path: str | Path, title: str = "") -> Path:
    """Step-by-step segmentation figure for the report (needs keep_steps=True)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = step_images(seg)
    cols = 4
    rows = -(-len(panels) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.4 * rows))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (name, im) in zip(axes.ravel(), panels):
        ax.imshow(im)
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
