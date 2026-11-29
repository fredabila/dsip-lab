"""Hand-crafted features for single-cell images (the classical alternative to a CNN).

Every feature has a physical meaning you can explain in the report:

* **Colour** (Lab and HSV, inside the cell only): Giemsa stains parasite chromatin
  dark purple, so infected cells shift in colour.
* **Dark spots**: parasites appear as small dark blobs inside the pale cell. We look for
  pixels much darker than the rest of the same cell (robust to overall stain strength).
* **Shape**: area, perimeter, circularity, solidity, eccentricity... Late-stage infected
  cells are often enlarged or misshapen.
* **Texture**: grey-level co-occurrence matrix (GLCM, Haralick features) and Laplacian
  energy. A uniform healthy cell has low contrast and high homogeneity; a parasite adds
  local structure.

``extract(crop)`` expects a cell on a black background (like the NIH malaria images and the
crops made by ``dsip convert-bbbc041`` and ``dsip.segment``).
"""

from __future__ import annotations

import cv2
import numpy as np

GLCM_LEVELS = 16
GLCM_OFFSETS = ((0, 1), (1, 1), (1, 0), (1, -1))  # 0, 45, 90, 135 degrees

FEATURE_NAMES: list[str] = [
    # colour
    "L_mean", "L_std", "a_mean", "a_std", "b_mean", "b_std",
    "S_mean", "S_std", "V_mean", "V_std",
    # dark spots (parasite chromatin)
    "L_p1", "L_p5", "dark_frac_2sd", "dark_frac_3sd", "dark_blobs", "largest_dark_blob_frac",
    "purple_frac_2sd", "L_min_contrast",
    # shape
    "area", "perimeter", "circularity", "solidity", "eccentricity", "extent", "equiv_diameter",
    # texture
    "glcm_contrast", "glcm_dissimilarity", "glcm_homogeneity", "glcm_energy", "glcm_correlation",
    "glcm_entropy", "laplacian_var", "hist_entropy",
]  # fmt: skip


def cell_mask(crop: np.ndarray) -> np.ndarray:
    """Mask of the cell in a dark-background crop: largest bright blob, holes filled.

    The background level is read from the image border, because contrast filters such as
    CLAHE lift a pure-black background to a dark grey."""
    gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
    bg = float(np.median(border))
    if bg > 60:
        return np.ones(gray.shape, bool)  # no dark background: use the whole image
    hi = float(np.percentile(gray, 90))
    m = (gray > bg + max(8.0, 0.25 * (hi - bg))).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return np.ones(gray.shape, bool)  # no black background: use the whole image
    m = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
    return filled.astype(bool)


def _glcm(q: np.ndarray, mask: np.ndarray, levels: int) -> np.ndarray:
    """Symmetric, normalised co-occurrence matrix averaged over 4 directions, using only
    pixel pairs that are both inside the cell."""
    h, w = q.shape
    total = np.zeros((levels, levels), np.float64)
    for dy, dx in GLCM_OFFSETS:
        y0, y1 = max(0, -dy), h - max(0, dy)
        x0, x1 = max(0, -dx), w - max(0, dx)
        a, b = q[y0:y1, x0:x1], q[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
        valid = mask[y0:y1, x0:x1] & mask[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
        p = np.bincount(a[valid] * levels + b[valid], minlength=levels * levels).reshape(levels, levels)
        p = p + p.T
        s = p.sum()
        if s:
            total += p / s
    s = total.sum()
    return total / s if s else total


def _glcm_props(p: np.ndarray) -> list[float]:
    levels = p.shape[0]
    i, j = np.meshgrid(np.arange(levels), np.arange(levels), indexing="ij")
    contrast = float(np.sum(p * (i - j) ** 2))
    dissimilarity = float(np.sum(p * np.abs(i - j)))
    homogeneity = float(np.sum(p / (1.0 + (i - j) ** 2)))
    energy = float(np.sqrt(np.sum(p**2)))
    mu_i, mu_j = np.sum(i * p), np.sum(j * p)
    sd_i = np.sqrt(np.sum(p * (i - mu_i) ** 2))
    sd_j = np.sqrt(np.sum(p * (j - mu_j) ** 2))
    correlation = float(np.sum(p * (i - mu_i) * (j - mu_j)) / (sd_i * sd_j)) if sd_i * sd_j > 1e-12 else 1.0
    nz = p[p > 0]
    entropy = float(-np.sum(nz * np.log2(nz)))
    return [contrast, dissimilarity, homogeneity, energy, correlation, entropy]


def extract(crop: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Feature vector (len(FEATURE_NAMES),) for one cell image (BGR uint8)."""
    if crop.ndim == 2:
        crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    if mask is None:
        mask = cell_mask(crop)
    mask = mask.astype(bool)
    if mask.sum() < 4:
        return np.zeros(len(FEATURE_NAMES), np.float32)

    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).astype(np.float32)
    L, A, B = lab[..., 0][mask], lab[..., 1][mask], lab[..., 2][mask]
    S, V = hsv[..., 1][mask], hsv[..., 2][mask]
    colour = [L.mean(), L.std(), A.mean(), A.std(), B.mean(), B.std(), S.mean(), S.std(), V.mean(), V.std()]

    # dark spots relative to this cell's own brightness
    l_mean, l_std = L.mean(), L.std() + 1e-6
    p1, p5 = np.percentile(L, [1, 5])
    dark2 = np.zeros(mask.shape, np.uint8)
    dark2[mask] = (L < l_mean - 2 * l_std).astype(np.uint8)
    n_blobs, _, stats, _ = cv2.connectedComponentsWithStats(dark2, connectivity=8)
    blob_areas = stats[1:, cv2.CC_STAT_AREA]
    blob_areas = blob_areas[blob_areas >= 3]
    purple = A - B  # Giemsa chromatin: high a* (magenta), low b* (blue)
    spots = [
        p1,
        p5,
        float(np.mean(L < l_mean - 2 * l_std)),
        float(np.mean(L < l_mean - 3 * l_std)),
        float(len(blob_areas)),
        float(blob_areas.max() / mask.sum()) if len(blob_areas) else 0.0,
        float(np.mean(purple > purple.mean() + 2 * (purple.std() + 1e-6))),
        float((l_mean - L.min()) / l_std),
    ]

    # shape
    m8 = mask.astype(np.uint8)
    contours, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(contours, key=cv2.contourArea)
    area = float(mask.sum())
    perimeter = float(cv2.arcLength(cnt, True)) or 1.0
    hull_area = float(cv2.contourArea(cv2.convexHull(cnt))) or area
    mom = cv2.moments(m8, binaryImage=True)
    mu20, mu02, mu11 = mom["mu20"], mom["mu02"], mom["mu11"]
    common = np.sqrt(max(0.0, (mu20 - mu02) ** 2 + 4 * mu11**2))
    lam1, lam2 = (mu20 + mu02 + common) / 2, (mu20 + mu02 - common) / 2
    ecc = float(np.sqrt(1 - lam2 / lam1)) if lam1 > 0 else 0.0
    ys, xs = np.nonzero(mask)
    bbox_area = float((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1))
    shape = [
        area,
        perimeter,
        float(4 * np.pi * area / perimeter**2),
        area / hull_area,
        ecc,
        area / bbox_area,
        float(np.sqrt(4 * area / np.pi)),
    ]

    # texture
    l_img = lab[..., 0].astype(np.uint8)
    q = (l_img.astype(np.int32) * GLCM_LEVELS) // 256
    glcm = _glcm_props(_glcm(q, mask, GLCM_LEVELS))
    lap = cv2.Laplacian(l_img, cv2.CV_32F, ksize=3)
    inner = cv2.erode(m8, np.ones((3, 3), np.uint8)).astype(bool)  # skip the cell border edge
    lap_var = float(lap[inner].var()) if inner.any() else 0.0
    hist = np.bincount(l_img[mask] // 8, minlength=32).astype(np.float64)
    hist /= hist.sum()
    hz = hist[hist > 0]
    texture = [*glcm, lap_var, float(-np.sum(hz * np.log2(hz)))]

    return np.asarray(colour + spots + shape + texture, np.float32)


def extract_many(images: list[np.ndarray], workers: int = 8) -> np.ndarray:
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(extract, images))
    return np.stack(rows) if rows else np.zeros((0, len(FEATURE_NAMES)), np.float32)
