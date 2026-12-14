# Beyond Population-Level Accuracy

**Personalized Sleep Duration and Quality Prediction with Uncertainty Calibration**

[Read the full project report (PDF)](SleepTracker-Report-GitHub.pdf)

This repository reproduces the sleep forecasting experiments in the report. Each PMData forecast uses information available by 18:00 in Oslo. The two outcomes are Fitbit minutes asleep that night and a next-morning self-rating of 4 or 5 out of 5. A separate LifeSnaps experiment tests next-date duration because its daily table lacks the same episode-level timing and subjective rating.

## Reproduce the analysis

Use a terminal in the repository root. The reference run used CPython 3.14 on macOS. Python 3.12 or 3.13 with the pinned scientific packages should also work.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py --download
python -m unittest discover -v
```

In Windows PowerShell, use `python` to create the environment and activate it with `.venv\Scripts\Activate.ps1`. The first run needs network access and approximately 270 MB for the input data. The download option retrieves missing files, verifies SHA-256 hashes, prepares both cohorts, fits the models, calibrates forecasts, evaluates the holdout periods and compares the generated summary tables with the reference results. Subsequent runs can use `python reproduce.py` offline with the same inputs.

**Quick review without downloading participant data.** After installing the dependencies, run `python reproduce.py --check-reference` to check selected values in the stored summaries. This does not retrain any model. Five synthetic tests can run without the data. Three more run when `outputs/cohort.csv` exists.

## Report guide

| Report | What to inspect | Reference result |
| --- | --- | --- |
| Table 1 | [Chronological splits](reference/splits.csv) | 963 / 297 / 269 duration nights and 692 / 223 / 170 rated nights |
| Table 2 | [Duration](reference/duration.csv) and [quality](reference/quality.csv) | History with personal intercepts has MAE 50.95 minutes, compared with 55.28 for the weekly mean |
| Table 3 | [Quality calibration](reference/quality.csv) | Brier scores of 0.1739 for personal recalibration and 0.1760 for smoothed recent frequency |
| Figure 1 | [Coverage and reliability](reference/calibration.png) and [bin counts](reference/reliability.csv) | Quality AUC is 0.768 pooled and 0.444 on same-person pairs |
| Table 4 | [Prediction intervals](reference/intervals.csv) | For 3,114 LifeSnaps observations, 80% coverage rises from 76.7% to 80.2% as width increases from 178.4 to 198.2 minutes |
| Section 8.1 | [Absolute error thresholds](reference/thresholds.csv) | 107 of 269 predictions within 30 minutes for the history model with personal intercepts, versus 91 for the weekly mean |

The [paired contrasts](reference/contrasts.csv) use 5,000 participant-level resamples with seed 680. Differences are the first method minus the second. Estimates condition on fitted models. The [availability counts](reference/availability.csv) describe features after history defaults are applied. The analysis is exploratory. No experiment here evaluates a clinical intervention or the effect of showing forecasts to users.

### Reading the model names

- `original` uses the prior seven nights and a weekend indicator. `original_offset` adds penalized participant intercepts during training.
- `full`, `offset` and `individual` use all six groups with a shared fit, shared slopes plus intercepts, or independent fits. `minus_*` removes one group at a time.
- Table 2 uses `_platt` for the quality comparisons. `loso_*` removes the test participant from training and calibration while allowing their earlier observations as inputs.
- Table 3 uses the original history classifier. The suffix `_pooled_offsets` means participant intercepts fitted on calibration labels. It is separate from personalization during training.
- `pm_harmonized` and `life_harmonized` use the same five duration-history features and frozen PMData coefficients. `life_local30` and `life_shrink30` update interval radii using up to 30 previously observed personal errors. Shrinkage gives the PMData radius a weight of 10/(n+10). If the personal quantile cannot be estimated, the full PMData radius is used. Coverage is empirical.

## Data sources and manual setup

Respect the original data providers’ terms. Raw records and individual predictions stay local. If a server limits requests, rerun the download command later. An existing file with a different hash stops the run to prevent a silent change in the study sample.

1. [PMData documentation](https://datasets.simula.no/pmdata/) and [Hugging Face mirror](https://huggingface.co/datasets/aai530-group6/pmdata). Place folders p01 through p16 under `data/pmdata/`. The required paths include `pmsys/wellness.csv` and Fitbit sleep, steps, calories, activity minutes and resting heart rate JSON files. The mirror lacks resting heart rate for p12 and p13. The [input manifest](inputs.sha256) lists all files relative to `data/`.
2. [LifeSnaps on Zenodo](https://doi.org/10.5281/zenodo.7229547). The downloader requests the daily CSV using byte ranges and checks the archive entry. If byte ranges are unavailable, extract `rais_anonymized/csv_rais_anonymized/daily_fitbit_sema_df_unprocessed.csv` from the linked archive to `data/lifesnaps/daily.csv`. Preserve its original bytes.

## Code layout

| File | Role |
| --- | --- |
| [reproduce.py](reproduce.py) | Input verification, pipeline and regression checks |
| [cohort.py](sleepstudy/cohort.py), [features.py](sleepstudy/features.py) | Night alignment, label availability, calendar and sensor features |
| [models.py](sleepstudy/models.py), [intervals.py](sleepstudy/intervals.py) | Regressions, probability calibration, conformal radii and rolling updates |
| [run.py](sleepstudy/run.py) | Ablations, participant holdouts, AUC decomposition, transfer and bootstrap |
| [plot.py](sleepstudy/plot.py) | Regenerate Figure 1 in black and white |
| [tests](tests/test_study.py) | Time cutoffs, missing dates, leakage checks, model isolation and ranking |

Generated files go to `outputs/`. The program checks all eight aggregate CSV files against `reference/` with numerical tolerances. Keep the generated cohort, per-participant summaries and predictions private.

## AI assistance

ChatGPT and Codex assisted with experimental design, implementation, execution, figure generation, analysis and documentation. The report describes the project motivation, interpretation and limitations.
