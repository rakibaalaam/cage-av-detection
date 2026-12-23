# CAGE: Covariate-Adjusted Gap Estimation for vehicle and pedestrian detection

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GITHUB-USERNAME/cage-av-detection/blob/main/notebooks/CAGE_AV_Detection_Colab.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Code, result tables and figures for the paper *Darker Than It Looks: Covariate-Adjusted Gap Estimation Reveals a Hidden Night-Time Penalty in Vehicle and Pedestrian Detection*.

The notebook trains YOLO detectors on BDD100K under three equal-budget data regimes. It scores every ground-truth pedestrian and vehicle in the official validation split as detected or missed. Then it decomposes the recall difference between day-clear and each adverse cell (night, dusk, rain, snow) into two parts:

- a **composition** term, which the measured object properties explain (size, occlusion, truncation, crowding, position, class, scene);
- a **residual** term, which is left after reweighting day-clear objects to the adverse object mix.

The primary estimator is a reweighted Oaxaca-Blinder estimator, checked against IPW, doubly robust and CEM estimators and a Monte Carlo study. Confidence intervals combine an image-cluster bootstrap with seed-to-seed variance.

## What is in the repository

```
notebooks/CAGE_AV_Detection_Colab.ipynb   the full pipeline (one notebook, Colab free tier)
notebooks/CAGE_SYNAUG_Amendment3_Colab.ipynb  protocol amendment 3: the SYN-AUG regime and its analysis
notebooks/CAGE_Sensitivity_PostHoc_Colab.ipynb  post hoc sensitivity analyses (no training)
results/tables/                           Tab01 to Tab19 as CSV and LaTeX
results/raw/                              per-run and per-regime results (CSV, JSON)
results/KEY_FINDINGS.md                   automatically generated summary of the confirmatory run
results/FIGURES_AND_TABLES.md             index of every table and figure
results/MANIFEST.json                     captions of every figure and table, run environment, figure layout audit
results/environment_history.json          software and hardware of every session
results/design.json                       image lists for the dev set, test cells and training draws
results/amendment3/                       protocol, results, tables and corrected training times of amendment 3
results/sensitivity/                      protocol and results of the post hoc sensitivity analyses
figures/notebook/                         the 21 figures produced by the notebook (PNG and PDF)
figures/paper/                            figures drawn for the paper (design, decomposition, levelling, synthetic validity, calibration)

```

The per-object prediction caches (`*.pkl`, about 12 MB) are not tracked. The notebook writes them to Google Drive, and they can be shared on request.

## Design at a glance

| Item | Setting |
|---|---|
| Data | BDD100K detection labels; seven cells from the time-of-day and weather tags; official validation split as the test set (8,699 images) |
| Regimes (6,000 images each) | CLEAR: day-clear only. SYN: same images, 5,142 rendered as synthetic adverse versions. BAL: real images balanced over the seven cells |
| Amendment 3 | SYN-AUG: CLEAR's 6,000 images, each load replaced by its SYN version with probability 0.5 (9 more runs) |
| Detectors | YOLO11n, YOLOv10n, YOLO11s, COCO-pretrained, 30 epochs, 640 px, seeds 0 to 2 (27 runs, 36 with amendment 3) |
| Primary endpoint | Residual recall gap (night-clear and night-rain vs day-clear) for pedestrians and vehicles at the dev-set F1-optimal threshold, IoU 0.5 |
| Inference | 200 image-cluster bootstrap draws plus seed variance, Welch-Satterthwaite t tests, Holm correction within detector |
| Secondary | Label-selection sensitivity, condition odds ratios, synthetic-benchmark validity, calibration (D-ECE, LaECE), seed ensembles (WBF), OpenVINO FP32/INT8 at 640/480/320 px, zero-shot DAWN and ExDark |

## Reproducing the results

1. Open the notebook in Google Colab with the badge above and choose `Runtime → Change runtime type → T4 GPU`.
2. Pick a profile in cell 1.1 ("Experiment configuration"): `SMOKE` (pipeline check, minutes), `LITE` (pilot) or `PAPER` (confirmatory run).
3. Run `Runtime → Run all`. Allow Google Drive access when asked. All outputs go to `MyDrive/CAGE_AV/<PROFILE>/`.
4. If the session disconnects, run all again. Finished stages are skipped, training resumes from its last epoch and prediction resumes from its last chunk.

The `PAPER` profile took about 23 GPU-hours of training on a Tesla T4, spread over several free Colab sessions, and amendment 3 about 8 more. The epoch-time logs repeat their last entry, so training times are reported without it (`scripts/correct_train_hours.py`). Datasets are downloaded from public mirrors with `kagglehub`. If a download is refused, add `KAGGLE_USERNAME` and `KAGGLE_KEY` as Colab secrets (never in the notebook itself).

Software used for the reported run: Python 3.13, PyTorch 2.14.1 (CUDA 13.0), Ultralytics 8.4.236, NumPy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1, SciPy 1.16.3. See `requirements.txt` and `results/environment_history.json`.

## Protocol amendment 3 (SYN-AUG)

`notebooks/CAGE_SYNAUG_Amendment3_Colab.ipynb` needs the finished `PAPER` folder on Google Drive. Run it once with `A3_MODE = "CHECK"` (a short pipeline check in a separate folder), then with `A3_MODE = "RUN"`. It writes to `MyDrive/CAGE_AV/PAPER_AMEND3/` and never to the `PAPER` folder. The amendment was recorded before any SYN-AUG training; its rules are in `results/amendment3/amendment3_protocol.json`.

## Post hoc sensitivity analyses

`notebooks/CAGE_Sensitivity_PostHoc_Colab.ipynb` re-estimates the decomposition of all 36 runs from their saved per-object scores, without training: with class and box geometry as the only covariates, with one confidence threshold for all runs (0.25, 0.32 or 0.50), and without weight trimming or ridge penalty. It was written after all other results were known. It needs the `meta`, `PAPER` and `PAPER_AMEND3` folders that the other notebooks write, and saves to `PAPER_SENS`. The reported run executed its cells on a local computer; the versions are in `results/sensitivity/environment_history.json`, and the agreement with the published estimates is in `results/sensitivity/reproduction_check.json`.

## Data sources

- BDD100K: http://bdd-data.berkeley.edu (use under the BDD100K license)
- DAWN: https://doi.org/10.17632/766ygrbt8y.3
- ExDark: https://github.com/cs-chan/Exclusively-Dark-Image-Dataset

The datasets are not redistributed here. Two figures, `Fig04_real_vs_synthetic` and `Fig21_qualitative`, show a few example photographs from BDD100K.

## Citation

If you use this code or the results, please cite the paper (details will be added on publication) or use `CITATION.cff`.

## License

Code: MIT (see `LICENSE`). Result tables and figures: CC BY 4.0, except the BDD100K photographs in `Fig04_real_vs_synthetic` and `Fig21_qualitative`, which stay under the BDD100K licence (see `NOTICE-BDD100K.txt`).
