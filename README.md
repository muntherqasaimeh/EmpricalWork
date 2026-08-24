# Reproducibility Package
## COSMIC-Based Effort Estimation for BI Dashboard Development

This package reproduces every table and figure in the manuscript that
depends on the machine-learning experiments: Tables 16, 17, 18, 19, 20,
A3, and Figure 4.

## Contents

| File | Reproduces | Depends on |
|---|---|---|
| `dataset1.csv` | Appendix Table A1 (50 projects) | — |
| `dataset2.csv` | Appendix Table A2 (100 projects) | — |
| `metrics.py` | Equations (2)-(11), incl. corrected LSD and SA | — |
| `models.py` | Table A3 (model configurations) | — |
| `run_cv.py` | Tables 17 and 18 | `metrics.py`, `models.py` |
| `descriptive_stats.py` | Table 16 | — |
| `sa_comparison.py` | Table 19 | output of `run_cv.py` |
| `resampling_check.py` | Table 20 | `metrics.py`, `models.py` |
| `figure4_ecdf.py` | Figure 4 | output of `run_cv.py` |

## Setup

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Tested with the exact package versions pinned in `requirements.txt`
(scikit-learn 1.8.0 specifically — see the note on hyperparameters
below on why the version matters).

## Running the full pipeline

```bash
python descriptive_stats.py     # -> table16.csv                (~1 second)
python run_cv.py                # -> table17_*.csv, table18_*.csv (~30 seconds)
python sa_comparison.py         # -> table19.csv                (~1 second, needs run_cv.py output)
python figure4_ecdf.py          # -> figure4_ecdf.png           (~1 second, needs run_cv.py output)
python resampling_check.py      # -> table20.csv                (~5-10 minutes; 10 subsamples x 11 models x 5 seeds x 10 folds)
```

Every script is independently runnable and prints its results to the
console in addition to writing a CSV, so you can spot-check any single
number without opening a spreadsheet.

## Methodology summary (see manuscript Section 4.2 for full detail)

- **Predictors**: ENTRY, READ, WRITE, EXIT, and CFP together (5
  features) for every model, on both datasets.
- **Cross-validation**: repeated 10-fold CV, 5 independent seeds
  (0, 7, 42, 123, 2024). For each seed, `KFold(n_splits=10,
  shuffle=True, random_state=seed)`; out-of-fold predictions from all
  10 folds are pooled before computing that seed's metrics. The 5
  seed-level values are then used to build a 95% CI (t-distribution,
  df=4).
- **Hyperparameters**: fixed, moderate values, set in advance — not
  tuned via grid or random search, to avoid any risk of
  hyperparameter selection leaking information from the
  cross-validation test folds. Exact values are in `models.py` and
  match Table A3.
- **Scaling**: for K-Nearest Neighbors and Support Vector Regressor,
  `StandardScaler` is wrapped inside an sklearn `Pipeline`. Because
  `.fit()` is called on the whole pipeline using only the training
  fold, the scaler's mean/variance are computed exclusively from
  training data — the held-out fold is only ever *transformed*, never
  used to fit the scaler.
- **LSD** (Equation 7): the bias-corrected formula from Foss,
  Stensrud, Kitchenham & Myrtveit (2003) — NOT a plain root-sum-of-
  squares. See the docstring in `metrics.py::lsd`.
- **SA / MAE_p0** (Equation 8): the exact random-guessing baseline
  P0 from Shepperd & MacDonell (2012), computed in closed form as
  the mean pairwise absolute difference across all N(N-1) ordered
  pairs of distinct projects — NOT a mean-substitution approximation.
  See the docstring in `metrics.py::mae_p0`.

## A note on scikit-learn's version

Several hyperparameters in `models.py` deliberately match
scikit-learn's own library defaults (e.g., KNN `n_neighbors=5`, SVR
`epsilon=0.1`) rather than being independently chosen. Library
defaults can change between scikit-learn versions, so
`requirements.txt` pins the exact version (1.8.0) used to produce
every number in the manuscript.

## What this package is

This is a cleaned, documented version of the same computational
pipeline used to produce the manuscript's results: the same formulas
(Equations 2-11), the same hyperparameters (Table A3), and the same
seeds. It is not an independent re-implementation built by a separate
process — it is the method itself, made runnable and readable by
others.

Running it reproduces the manuscript's numbers because it is the same
procedure, not because two different approaches happened to agree.
The purpose of releasing it is the standard meaning of
"reproducibility": anyone can now re-run the documented method
themselves and confirm they get the same output, rather than having
to trust that the method was applied correctly.

The `reference_output/` folder contains the CSVs and figure produced
by running this exact code, included as a reference so you can diff
your own re-run against it directly.
