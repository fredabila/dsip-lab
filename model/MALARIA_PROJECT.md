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
| **BBBC041** (Broad Institute) | 1,328 whole smear images in the download (1,208 training, 120 test; the website says 1,364), P. vivax, ~86,000 labelled cells | Detection, segmentation, parasitaemia, cell crops | CC BY-NC-SA 3.0 |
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

- `<smear>/<parasitized|uninfected>/*.png`: one image per red blood cell, background blacked out and cropped tightly, just like the cells the segmentation cuts out. These come from the **train smears only**, so the cell classifiers never train on cells from the `valid` and `test` smears.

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

Cells touching the image edge are dropped, because they can't be measured fully.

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
- It also chooses the **score cut-off** on the validation split, which keeps the real mix of cells. Training is half infected, but only about 3% of real cells are, so at 0.5 most alarms would be false. `parasitaemia` and the demo use the saved cut-off; `--threshold` overrides it.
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
| `valid` | A random 15% of the official training smears | How well each method works on smears similar to training. Slightly optimistic for the detector, which uses these smears to choose its best weights, and for anything you tuned on them |
| `test` | The official BBBC041 test smears. They differ from training: 1944×1383 JPEG instead of 1600×1200 PNG, and mostly early "ring" parasites (56% of infected cells) where training is mostly trophozoites (69%) | How well each method copes with smears that look different (a possible **domain shift**). Use it once, at the end |

If there is a gap between the two rows, discuss what could explain it.

---

## Live demo

```bash
pip install -e ".[demo]"
dsip smear-demo --classical runs/malaria_bbbc041_cells/classical_rf_<time> --samples data/demo_smears
```

This opens a web page at <http://127.0.0.1:7860>. Choose or upload a smear and it outlines every cell, numbers the ones that look infected, estimates the parasitaemia and shows each processing step. Add `--detector-config configs/malaria_detection.yaml` to show YOLO next to it, and `--note "..."` to say how the model was trained.

- `--samples` is any folder of smears. Put a `ground_truth.csv` from `convert-bbbc041` in it to show the expert counts. Use smears the model was **not** trained on (`valid` or `test`).
- If the model is still preliminary, say so in `--note` and when presenting. Don't show only the smears it gets right.
- Only load `model.joblib` files from people you trust: opening one can run code.

## Suggested experiments for the report

1. **Does preprocessing help the classical pipeline?** Add `clahe` or `homomorphic` to `preprocess:` in `malaria_bbbc041_cells.yaml` (with a new `name:`), then rerun `prepare` and `classical`. These filters run on each single cell crop. Don't use `reinhard_normalize` there: on a single cell it rescales every cell to the same colours and washes out the parasite. To normalise colour, normalise the whole smear before the cells are cut out: see [Second look](#second-look-colour-normalisation-4-december-2026).
2. **Which features matter?** Discuss `feature_importance.png`. The dark-spot features should rank highly. Is that what you expected?
3. **SVM vs Random Forest vs YOLO** on identical test cells: the `dsip compare` table.
4. **Segmentation quality:** cell-count error and localisation F1 from `summary.json`. Where does watershed fail (clumps, overlapping cells, debris)? Use the overlay images.
5. **Parasitaemia accuracy:** MAE and bias for each method, and the scatter plot.
6. **Cross-dataset test (advanced):** train the classifier on the NIH cells (`configs/malaria_cells.yaml`, P. falciparum) and test on BBBC041 smears (P. vivax), to see how well it generalises to another lab and species.
7. **Cost:** seconds per image for each method, CPU vs GPU.

## Results (1 December 2026)

Full BBBC041: 1,027 training, 181 validation and 120 test smears. The settings, including each method's cut-off, were fixed on training and validation smears, and the test smears were used once.

| Method | Mean parasitaemia error, validation | **Test** | Infected cells counted on test (truth 303) | Cell localisation F1, test |
|---|---|---|---|---|
| YOLO detector (confidence 0.45) | 0.96 points | **2.95** | 221 | 0.924 |
| SVM (cut-off 0.761) | 1.61 | **5.38** | 19 | 0.801 |
| Random Forest (cut-off 0.863) | 1.65 | **5.69** | 0 | 0.801 |
| Always answering 0% | 2.70 | **5.69** | 0 | |

- **YOLO is clearly better, but not accurate on single smears:** worst error 23.1 points, correlation with the truth 0.26. Detection on the test smears: mAP@0.5 0.869, precision 0.837, recall 0.874.
- **The classical classifiers fail on the test smears.** Those images are much paler (mean saturation of healthy cells about 20, against 99 in a few validation smears). On 8 test smears, looked at after the test, the Random Forest still ranked cells well (AUC 0.96) but no score reached its cut-off; the SVM's AUC was 0.74.
- **Single cells from the training smears** (10,238 held out, 277 infected) are easy for all three: AUC 0.992 (SVM), 0.991 (Random Forest), 0.993 (YOLO classifier). This does not carry over to the test images.
- **Don't tune against the test smears.** A fix such as stain normalisation has to be developed on training and validation smears, and a new test run must be reported as a second look, next to these numbers.

## Second look: colour normalisation (4 December 2026)

**Why the classical classifiers failed.** We measured the colour of every smear without using any labels: the cell pixels and the background pixels found by the segmentation mask.

| Median per smear | Train (1,027) | Valid (181) | Test (120) |
|---|---|---|---|
| Cell saturation (0 = grey) | 99.5 | 98.8 | **20.7** |
| Background lightness L (255 = white) | 229 | 228 | **157** |
| Cell-to-background contrast in L | 125 | 126 | **30** |

The test smears have a grey background, almost colourless cells and a quarter of the contrast. Not one training smear has a background that dark, and only one has contrast that low, so the classifiers never saw anything like a test smear.

**The fix** (`dsip/stain.py`, config `configs/malaria_bbbc041_cells_norm.yaml`):

- `normalise_smear` changes the whole smear, before any cell is cut out, to look like the training smears. Lightness gets a two-point stretch: the background goes to the training background level, the cells to the training cell level. Colour: the background is made neutral, then the cells' colour is rotated and scaled onto the training purple. The colour is smoothed first and the scaling is capped at 4×, because the test JPEGs have so little colour that stronger scaling only amplifies noise. Segmentation still runs on the original smear.
- Colour augmentation (`classical: {colour_augment: 1}`): every training crop gets one extra copy with less colour, a shifted hue and slight blur.
- A model trained with `smear_normalise: true` normalises new smears itself, in `dsip parasitaemia` and `dsip smear-demo`.

```bash
dsip convert-bbbc041 --src data/raw/malaria --out data/raw/bbbc041_yolo \
    --cells-out data/raw/bbbc041_cells_norm --normalise --overwrite
dsip prepare   -c configs/malaria_bbbc041_cells_norm.yaml
dsip classical -c configs/malaria_bbbc041_cells_norm.yaml
```

**Checked before the test.** We made test-like copies of the 181 validation smears: background darkened to the test level, contrast cut to a quarter, colour cut to 20%, slight blur and JPEG compression. The normalised Random Forest was then fixed as the headline model, before the test smears were opened.

Mean parasitaemia error in percentage points (truth: 307 infected cells in the validation smears, 303 in the test smears):

| Method | Valid | Faded valid | **Test (second look)** | Infected cells counted on test | of which really infected |
|---|---|---|---|---|---|
| YOLO detector (1 December) | 0.96 | | **2.95** | 221 | |
| SVM, original colours | 1.61 | 2.70 (0 found) | **5.38** | 19 | |
| Random Forest, original colours | 1.66 | 2.70 (0 found) | **5.67** | 1 | |
| **Random Forest, normalised (headline)** | 1.91 | 1.84 | **5.10** | 268 | 95 (35%) |
| SVM, normalised | 2.25 | 2.07 | **4.43** | 345 | 85 (25%) |
| Always answering 0% | 2.70 | 2.70 | **5.69** | 0 | |

"Really infected" means the cell's segmented outline overlaps an expert's infected box (IoU ≥ 0.5). Outlines that are slightly off are not counted, so these numbers can be a little low.

- **Without normalisation, the classical classifiers still fail.** This run reproduces the 1 December numbers, and the faded validation copies fail in the same way, so they are a reasonable stand-in for the colour difference.
- **Normalisation helps, but much less on the real test smears than on the faded copies.** The headline Random Forest goes from finding 1 infected cell to finding 95 of 303, but 65% of the cells it calls infected are healthy. Its count of 268 is close to 303 mainly because false alarms and missed cells roughly cancel. Smear by smear, its estimate does not follow the truth (correlation −0.07), and its error is only a little better than always answering 0%.
- **The normalised SVM has the lowest classical error (4.43, correlation 0.28),** but the Random Forest was chosen as the headline before the test run, and choosing again now would be tuning on the test.
- **On normal-looking smears, normalisation costs a little:** 1.91 against 1.66 points for the Random Forest, and AUC on single cells 0.980 against 0.990. The colour-jittered training makes the models count more cells as infected.
- **What colour does not explain.** The faded copies only imitate colour, contrast, blur and JPEG compression. The real test smears also hold mostly early ring-stage parasites (56%, against mostly trophozoites in training), and their cells look blurrier, with pale centres. Normalisation cannot fix that, which is probably why the gain on the real test is much smaller.
- **YOLO is still clearly better (2.95).** The test smears were used for the second time here. Any further change must again be developed without them.

## Known limitations (put these in the report)

- **White blood cells:** the classical pipeline counts every segmented cell, including the rare white blood cells, and its classifier only knows parasitized vs uninfected. The YOLO detector has a separate `wbc` class.
- **Different cell cut-outs:** the classical classifier is trained on crops cut from the expert boxes, but at test time it sees cells cut out by the segmentation. Both are masked and cropped tightly, but the outlines are found in different ways (a box around a touching pair can include part of the neighbour), so the pictures aren't identical.
- **Domain shift:** even the official test smears look different enough to break the classical classifiers (see the results). Smear colour normalisation recovers part of it, not all (see the second look). Expect the same or worse on smears from another clinic.
- **Patients:** BBBC041 doesn't list patient IDs in its annotation files, and its images come from three sources. Smears from one patient may be in both train and valid, which would make `valid` scores optimistic.
- **Annotations:** cells marked "difficult" are dropped from both training and the ground truth.

## Who does what (suggested)

| Member | Owns |
|---|---|
| OpenCV | Steps 2–3: segmentation tuning, feature analysis, preprocessing experiments, segmentation figures |
| Detection | Step 4: detector and YOLO classifier training on Kaggle, mAP results |
| Both | Step 5: comparison tables, parasitaemia analysis, report and demo |
