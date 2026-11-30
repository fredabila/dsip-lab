# Malaria project: classical image processing vs deep learning

*Part of [DSIP Lab](../README.md). Read [SAFETY.md](../SAFETY.md) first, then the [setup steps in the main guide](README.md#3-option-b-your-own-laptop).*

**Goal.** Count red blood cells in a Giemsa-stained blood smear and estimate the **parasitaemia**: the percentage of red blood cells that are infected. Do it in two ways and compare them:

| | Classical pipeline (OpenCV side) | Deep learning (detection side) |
|---|---|---|
| Find the cells | Otsu threshold, morphology, distance transform, watershed | YOLO detector finds the boxes |
| Decide infected / not | Hand-crafted colour, shape and texture features with an SVM or Random Forest | YOLO class of each box |
| Strengths | Explainable, no GPU, little data | Usually more accurate, learns its own features |

Both are scored against the same expert annotations, on smears neither has seen.

> ⚠️ Educational project only. Not a diagnostic tool.

> 🚀 **Fastest route:** open [notebooks/malaria_project.ipynb](notebooks/malaria_project.ipynb) in Kaggle or Colab and run it top to bottom. It does every step on this page on a free GPU.

---

## The data

| Dataset | What it has | Used for | Licence |
|---|---|---|---|
| **BBBC041** (Broad Institute) | 1,364 whole smear images (P. vivax), ~80,000 cells with boxes and classes | Detection, segmentation, parasitaemia, cell crops | CC BY-NC-SA 3.0 |
| **NIH malaria cell images** | 27,558 single-cell crops (P. falciparum), parasitized / uninfected | Cell classifier (extra experiment) | Check the download page |

- BBBC041: <https://bbbc.broadinstitute.org/BBBC041>. Download `malaria.zip` (2.3 GB) and unzip it into `model/data/raw/malaria/`. The folder should contain `training.json`, `test.json` and `images/`.
- NIH: see [section 4 of the guide](README.md#4-your-first-model-step-by-step-malaria-example).
- Cite both in the report. BBBC041 asks for: *"We used image set BBBC041v1, available from the Broad Bioimage Benchmark Collection [Ljosa et al., Nature Methods, 2012]."*

---

## The whole workflow

Run everything from the `model/` folder. Steps 2–3 belong to the OpenCV member, step 4 to the detection member, and step 5 to both. Steps 2, 3 and 4 can run in parallel once step 1 is done.

### 1. Convert BBBC041 (one person, once)

```bash
dsip convert-bbbc041 --src data/raw/malaria --out data/raw/bbbc041_yolo
```

This writes two separate folders.

`data/raw/bbbc041_yolo/` holds the **whole smears**, for the detector:

- `train/`, `valid/` and `test/` folders in YOLO format, plus `data.yaml`, with classes `rbc`, `wbc` and `parasitized`. The four parasite life stages (ring, trophozoite, schizont, gametocyte) are merged into `parasitized`; use `--scheme stages` to keep them separate.
- `ground_truth.csv`: for every smear, the true cell counts and parasitaemia.

`data/raw/bbbc041_cells/` holds the **single cells** ("crops": one cell cut out of a smear), for the cell classifiers:

- `<smear>/<parasitized|uninfected>/*.png`: one image per red blood cell, background blacked out and cropped tightly, just like the cells the segmentation cuts out. These come from the **train smears only**, so the `valid` and `test` smears stay unseen.

Keep the two folders separate. If the single cells end up inside the smear folder, the detector learns from them as "smears with no cells".

> **Converted BBBC041 before this fix?** Your smear folder has a `crops/` folder inside it, so any detector prepared from it was trained on wrong data. Rerun `convert-bbbc041` with `--overwrite`, then `dsip prepare` with `--overwrite` for both BBBC041 configs, and train again.

Quick test first: add `--limit 20 --overwrite`.

### 2. Segmentation: find and count the cells (OpenCV member)

```bash
dsip segment data/raw/bbbc041_yolo/test/images/<some image>.png
```

This saves `figures/segmentation/<image>_segmentation.png`, a 7-panel figure ready for the report:

1. input
2. foreground signal after **top-hat illumination correction**
3. Otsu + morphology
4. distance transform
5. **h-maxima** markers
6. watershed
7. result

Cells touching the image edge are dropped. The BBBC041 experts didn't label them either.

Tune it if needed:

| Problem in the figure | Try |
|---|---|
| Touching cells counted as one | `--split-depth 0.05` (smaller = split more; default 0.1) |
| Single cells split in two | `--split-depth 0.2` |
| Background specks counted as cells | `--min-area 2000` |
| Pale cells missed | `--signal saturation` |
| You want edge cells counted | `--keep-border` |

**Tune on `train` or `valid` smears, never on `test`.** Otherwise your test result is optimistic.

The code is in [dsip/segment.py](dsip/segment.py). Each step is commented with the theory.

### 3. Classical classifier: features with an SVM or Random Forest (OpenCV member)

```bash
dsip prepare   -c configs/malaria_bbbc041_cells.yaml
dsip classical -c configs/malaria_bbbc041_cells.yaml
```

- `prepare` splits the crops **by smear** (no cell from one smear can be in both train and test) and balances the training split. About 95% of cells are uninfected.
- `classical` computes 33 features per cell (see [dsip/features.py](dsip/features.py)), chooses the SVM / Random Forest settings on the validation split, and evaluates on the test split.
- The results go in `runs/malaria_bbbc041_cells/classical_svm_<time>/` and `classical_rf_<time>/`. You get the same metrics and plots as YOLO (sensitivity, specificity, ROC, confusion matrix), plus `feature_importance.png` and `feature_distributions.png` for the Random Forest.

The features:

| Group | Features | Why they work |
|---|---|---|
| Colour | Lab and HSV mean/std inside the cell | Giemsa stains parasite chromatin purple |
| Dark spots | % of pixels much darker than the cell's own average, number and size of dark blobs, "purple" pixels | The parasite is a small dark blob inside a pale cell |
| Shape | Area, perimeter, circularity, solidity, eccentricity, extent | Infected cells can be enlarged or deformed |
| Texture | GLCM contrast, homogeneity, energy, correlation, entropy; Laplacian variance | A parasite adds local structure to a smooth cell |

### 4. Deep learning: the YOLO detector and classifier (detection member)

On Kaggle or Colab (the [malaria notebook](notebooks/malaria_project.ipynb) runs every step below):

```bash
dsip prepare -c configs/malaria_detection.yaml      # uses data/raw/bbbc041_yolo
dsip train   -c configs/malaria_detection.yaml      # reports mAP50, precision, recall

dsip train   -c configs/malaria_bbbc041_cells.yaml  # YOLO classifier on the same cell crops
```

Download the run folders afterwards (Kaggle sessions are deleted when they end).

### 5. Compare: the headline results (both)

**Cell classification, same crops and same split:**

```bash
dsip compare --out results/cell_classification.csv
```

This gives one table, with one row per method: YOLO classifier, SVM and Random Forest.

**Parasitaemia on whole test smears:**

```bash
dsip parasitaemia --data data/raw/bbbc041_yolo \
    --classical runs/malaria_bbbc041_cells/classical_svm_<time> \
    --detector-config configs/malaria_detection.yaml
```

It saves these in `runs/parasitaemia/<time>/`:

- `summary.json`: for each method:
  - parasitaemia **mean absolute error** (in percentage points), **bias** (does it over- or under-estimate?) and correlation
  - cell-count error
  - cell localisation precision/recall/F1 (a box counts as found when IoU ≥ 0.5)
  - smear-level sensitivity/specificity ("is this smear positive at all?")
  - speed per image
- `per_image.csv`: one row per smear. Use it to find and discuss the worst cases.
- `parasitaemia_scatter.png`: estimated vs true parasitaemia, one panel per method.
- `*_classical.png` / `*_detector.png`: smears with infected cells in red. Use them as figures.

You can run it with just `--classical` (no GPU needed) or just `--detector-config`.

**Run it twice, and report both:**

| `--split` | Smears | What it measures |
|---|---|---|
| `valid` | Held-out smears from the same lab and microscope as training | How well each method works "at home" |
| `test` | The official BBBC041 test smears, from a **different microscope** (1944×1383 JPEG vs 1600×1200 PNG), with more early-stage "ring" parasites (training is mostly trophozoites) | How well each method copes with a new lab (**domain shift**) |

The gap between the two rows is one of the most interesting results you can show.

---

## Suggested experiments for the report

1. **Does preprocessing help the classical pipeline?** Add `clahe`, `reinhard_normalize` or `homomorphic` to `preprocess:` in `malaria_bbbc041_cells.yaml` (with a new `name:`), then rerun `prepare` and `classical`.
2. **Which features matter?** Discuss `feature_importance.png`. The dark-spot features should rank highly. Is that what you expected?
3. **SVM vs Random Forest vs YOLO** on identical test cells: the `dsip compare` table.
4. **Segmentation quality:** cell-count error and localisation F1 from `summary.json`. Where does watershed fail (clumps, overlapping cells, debris)? Use the overlay images.
5. **Parasitaemia accuracy:** MAE and bias for each method, and the scatter plot.
6. **Cross-dataset test (advanced):** train the classifier on the NIH cells (`configs/malaria_cells.yaml`, P. falciparum) and test on BBBC041 smears (P. vivax), to see how well it generalises to another lab and species.
7. **Cost:** seconds per image for each method, CPU vs GPU.

## What we found when testing on real BBBC041 smears

Before handing this over, we ran every step on a small sample of the real data: 4 training and 4 test smears. That's too few for real results, but enough to see how the methods behave:

- **Segmentation works well on typical smears** (cell localisation F1 about 0.8–0.95), after adding top-hat illumination correction (the corners of many images are darker) and h-maxima seeds (stops single lumpy cells being split in two).
- **Very dense, heavily infected smears are hard for the classical pipeline** (F1 about 0.35): cells touch in long chains and debris is everywhere. A learned detector should do much better here. Show this in the report.
- **Domain shift is real.** A classifier trained on training-lab cells gave infected test-lab cells much lower scores (mean 0.26 vs 0.89 at home). The ranking survives, but the 0.5 threshold doesn't. Ideas to discuss or try: colour/stain normalisation (`reinhard_normalize`), and features that don't depend on absolute colour.
- **The Random Forest transferred better than the SVM** from training crops to segmented cells. Try both with `--classical`.
- **The annotations have gaps:** a few complete, clearly visible cells (even infected ones) have no box. Some "false positives" are really missing labels.

## Known limitations (put these in the report)

- **White blood cells:** the classical pipeline counts every segmented cell, including the rare white blood cells, and its classifier only knows parasitized vs uninfected. The YOLO detector has a separate `wbc` class.
- **Different cell cut-outs:** the classical classifier is trained on crops cut from the expert boxes, but at test time it sees cells cut out by the segmentation. Both are now masked and cropped tightly the same way, but segmentation outlines aren't perfect, and that costs some accuracy, more for the SVM than the Random Forest.
- **Domain shift:** BBBC041 comes from specific microscopes and labs. Results won't directly carry over to smears from a Ghanaian clinic.
- **Annotations:** cells marked "difficult" are dropped from both training and the ground truth.

## Who does what (suggested)

| Member | Owns |
|---|---|
| OpenCV | Steps 2–3: segmentation tuning, feature analysis, preprocessing experiments, segmentation figures |
| Detection | Step 4: detector and YOLO classifier training on Kaggle, mAP results |
| Both | Step 5: comparison tables, parasitaemia analysis, report and demo |
