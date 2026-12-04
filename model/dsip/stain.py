"""Smear-level colour normalisation and colour augmentation for blood smears.

The BBBC041 test smears were photographed differently from the training smears: grey
background (L about 157 instead of 229), pale, almost colourless cells (saturation about 21
instead of 99) and a quarter of the contrast. A classifier trained on the training colours
fails on them. ``normalise_smear`` maps every smear onto the training look, using only
label-free statistics of the smear itself:

* lightness: a two-point linear stretch that puts the background and the cells at the
  training medians (dark parasite spots stay darker than the rest of the cell);
* colour: the background is moved to neutral grey, then the (a, b) colour plane is rotated
  and scaled so the cells' median colour lands on the training cells' colour. The colour
  channels are smoothed first and the gain is capped, because a nearly colourless JPEG has
  little colour to recover and a large gain only amplifies noise.

Run it on the WHOLE smear before cells are cut out, never on single cell crops: a crop-level
normalisation would rescale each cell to the same colour and erase the parasite.

``colour_jitter`` makes training crops look like what normalisation leaves behind on
unfamiliar smears (less colour, shifted hue, softer focus), so the classifier learns to rely
less on the exact hue.
"""

from __future__ import annotations

import cv2
import numpy as np

# Medians over the 1,027 BBBC041 training smears (OpenCV 8-bit LAB), measured on the cell
# pixels and background pixels of the segmentation foreground mask.
TRAIN_TARGET = {"bg_L": 229.0, "cell_L": 104.0, "bg_a": 127.5, "bg_b": 127.3, "cell_a": 138.8, "cell_b": 103.6}

MAX_COLOUR_GAIN = 4.0
CHROMA_SMOOTH_SIGMA = 3.0


def _foreground(img: np.ndarray) -> np.ndarray:
    from dsip.segment import foreground_mask

    fg = foreground_mask(img) > 0
    # a blank or nearly blank image has no usable split between cells and background
    if fg.sum() < 0.01 * fg.size or (~fg).sum() < 0.01 * fg.size:
        return np.zeros_like(fg)
    return fg


def normalise_smear(img: np.ndarray, target: dict[str, float] | None = None) -> np.ndarray:
    """Map a whole BGR smear onto the training smears' lightness and colour.

    Returns the image unchanged when cells and background cannot be told apart."""
    t = {**TRAIN_TARGET, **(target or {})}
    fg = _foreground(img)
    if not fg.any():
        return img.copy()
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]

    bg_L, cell_L = float(np.median(L[~fg])), float(np.median(L[fg]))
    L2 = t["cell_L"] + (L - cell_L) * (t["bg_L"] - t["cell_L"]) / max(bg_L - cell_L, 1.0)

    a = cv2.GaussianBlur(a, (0, 0), CHROMA_SMOOTH_SIGMA)
    b = cv2.GaussianBlur(b, (0, 0), CHROMA_SMOOTH_SIGMA)
    a0, b0 = a - np.median(a[~fg]), b - np.median(b[~fg])
    v = np.array([np.median(a0[fg]), np.median(b0[fg])])
    goal = np.array([t["cell_a"] - t["bg_a"], t["cell_b"] - t["bg_b"]])
    gain = min(np.linalg.norm(goal) / max(float(np.linalg.norm(v)), 1.0), MAX_COLOUR_GAIN)
    theta = np.arctan2(goal[1], goal[0]) - np.arctan2(v[1], v[0])
    c, s = np.cos(theta) * gain, np.sin(theta) * gain
    a2 = t["bg_a"] + c * a0 - s * b0
    b2 = t["bg_b"] + s * a0 + c * b0

    out = np.dstack([L2, a2, b2]).clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_LAB2BGR)


def colour_jitter(crop: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random colour loss, hue shift and blur on the cell pixels of a black-background crop."""
    cell = crop.max(axis=2) > 0
    if not cell.any():
        return crop.copy()
    out = crop
    sigma = rng.uniform(0.0, 1.5)
    if sigma > 0.3:
        out = cv2.GaussianBlur(out, (0, 0), sigma)
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32)
    a0, b0 = lab[..., 1] - 128.0, lab[..., 2] - 128.0
    gain = rng.uniform(0.3, 1.0)
    theta = np.deg2rad(rng.uniform(-30.0, 30.0))
    c, s = np.cos(theta) * gain, np.sin(theta) * gain
    lab[..., 1] = 128.0 + c * a0 - s * b0
    lab[..., 2] = 128.0 + s * a0 + c * b0
    # contrast within the cell: shrink or stretch lightness around the cell's mean
    L = lab[..., 0]
    m = float(L[cell].mean())
    lab[..., 0] = m + (L - m) * rng.uniform(0.7, 1.1)
    res = cv2.cvtColor(lab.clip(0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    res[~cell] = 0
    return res
