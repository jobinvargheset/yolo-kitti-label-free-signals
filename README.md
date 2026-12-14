# Do label-free signals show where YOLO detectors fail on pedestrians and cyclists?

Code, written design, saved model outputs and statistics for the article

> Varghese, J. *Do label-free signals show where YOLO detectors fail on pedestrians and cyclists? An evaluation with ground truth on KITTI.* Unpublished manuscript.

Four COCO-pretrained detectors (YOLOv8n, YOLOv8s, YOLO11n, YOLO26n; no fine-tuning) were run on the 21 annotated training sequences of the KITTI tracking benchmark (8,008 frames). Three signals that need no labels were then compared with the real errors: the stability of tracked boxes, disagreement after flipping the image, and Eigen-CAM saliency maps.

## Main results (YOLOv8n)

| Test | Estimate (95% CI) | Holm-adjusted p |
|---|---|---|
| P1 Average precision, car minus pedestrian | 0.271 (0.191 to 0.423) | 0.004 |
| P2 Average precision, car minus cyclist | 0.790 (0.618 to 0.868) | 0.004 |
| P3 Rank correlation of box stability with recall | 0.27 (−0.08 to 0.60) | 0.31 |
| P4a Stability, pedestrian minus car, adjusted for height | −0.051 (−0.100 to −0.002) | 0.16 |
| P4b Stability, cyclist minus car, adjusted for height | −0.025 (−0.137 to 0.088) | 0.67 |
| P5 AUROC of flip disagreement for false positives | 0.717 (0.694 to 0.752) | 0.004 |
| P6 Insertion area, Eigen-CAM minus random map | 0.014 (−0.009 to 0.046) | 0.41 |
| P7 Deletion area, Eigen-CAM minus random map | 0.052 (0.014 to 0.084), wrong direction | < 0.001 |
| P8 Insertion area of Eigen-CAM, car versus person and bicycle | medians 0.453 and 0.192 | < 0.001 |

Low confidence alone separated false from true positives better than flip disagreement (AUROC 0.860).

## Two stages of the first run were faulty

Read this before using any file in `results/`.

1. **Tracking.** The tracker was reset on every frame. In `results/`, the files `tracks_*`, `tss_pairs_*`, `units.csv` and tests P3, P4a and P4b are **invalid**. The repeat is in `tracking_fix/`.
2. **Eigen-CAM.** Pixels with equal values were ranked from the top of the image to the bottom. `results/faithfulness.csv` and tests P6, P7 and P8 there are **invalid**. The repeat is in `eigencam_fix/`. The correction changed P6 from significant to not significant.

Also, the Kaggle copy of KITTI names sitting people `Person`, so the planned rule to ignore them was not applied in the first run. It is applied in `analysis/`. `results/SUMMARY.md` and `results/primary_tests.csv` describe the **first** run and are kept only as a record. The final numbers are in `analysis/`.

`DESIGN.md` was written before the first run, and each `FIX_NOTE.md` before its repeat, after the faulty results had been seen. The test definitions were not changed. None of these documents was deposited in a public registry. Where `DESIGN.md` says "the original paper", it means an earlier, unpublished draft of this article.

## Contents

| Path | What it is |
|---|---|
| `DESIGN.md` | Questions, rules and the nine primary tests |
| `yolo_vru_rerun.py`, `.ipynb` | First run: detection, flipping, tracking, Eigen-CAM, input sizes, speed. The notebook holds the same code (built by `make_notebook.py`). |
| `results/` | Output of the first run, with two warning files |
| `tracking_fix/`, `eigencam_fix/` | The two repeats: note, code, notebook, output and log. The Eigen-CAM notebook has `detections.csv` written into it; its script has only a placeholder there. |
| `analysis/` | Final statistics and the scripts that make them |
| `figures/` | Scripts and files for Figures 1–11 and S1–S4. Figures 1–3 are drawings with invented example values; all others are plotted from the saved results. |
| `make_gt.py` | Builds the annotation tables from the KITTI labels |
| `run_analysis.py` | Repeats every step in `analysis/` |
| `verify_results.py` | Quick check of the main numbers |

## Not included

- **KITTI images and annotations.** Get them from the [KITTI website](https://www.cvlibs.net/datasets/kitti/eval_tracking.php) under their own licence (CC BY-NC-SA 3.0). The runs used the Kaggle copy `leducnhuan/kitti-tracking`.
- **Detector weights.** Ultralytics downloads them when the notebooks run.

## Check the main numbers (no KITTI files, no GPU)

```
pip install -r requirements.txt
python verify_results.py
```

## Repeat the whole analysis (KITTI labels needed, no images or GPU)

```
python make_gt.py path/to/training/label_02
python run_analysis.py
python figures/make_diagrams.py
python figures/make_figures.py
```

`run_analysis.py` overwrites the files in `analysis/`. It ends with two added steps: `extra_figures.py` (post hoc breakdowns for the figures, with no new tests) and `check_equations.py` (recomputes saved results from the article's equations). The figure scripts also write large EPS and TIFF files; set `DRAFT=1` to write PNG only. `tracking_fix/test_guard.py` and `eigencam_fix/test_local.py` are small tests; run each from its own folder. The first one also needs `results/gt.csv.gz`.

## Repeat the model runs

Open a notebook on Kaggle, add the dataset `leducnhuan/kitti-tracking` and turn the internet on. The first notebook used one GPU; the two repeats ran on the CPU. The first notebook still contains both faults, so use the repeats for tracking and Eigen-CAM. Boxes can differ slightly between machines and software versions.

## Acknowledgement

Nirmal Gaud (Cognitia Research, Think(AI)) assisted with the Python coding of the Kaggle notebooks.

## Use of AI

Claude (Anthropic) was used under the author's direction to write and check the code and to draft the documents in this repository.

## Licence

MIT for the code written for this study. KITTI keeps its own terms. The notebooks use Ultralytics, which is not included here and is licensed separately (AGPL-3.0 or a commercial licence).
