"""
resampling_check.py
---------------------
Reproduces Table 20 (Section 6.2): subsamples Dataset 2 down to
Dataset 1's sample size (N=50) ten times, without replacement, and
re-evaluates all 11 models under the same repeated 10-fold CV
protocol, to test whether sample size alone explains Dataset 2's
higher accuracy.

Subsample seeds: 1 through 10 (independent of the 5 CV seeds used
for the main experiment in run_cv.py).

Usage:
    python resampling_check.py
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from models import build_models, MODEL_NAMES, FEATURE_COLUMNS, SEEDS, N_SPLITS
from metrics import r_squared

SUBSAMPLE_SEEDS = list(range(1, 11))  # 10 independent subsamples


def cv_r2(X, y, model_name, cv_seed):
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=cv_seed)
    y_true_oof, y_pred_oof = [], []
    for train_idx, test_idx in kf.split(X):
        model = build_models(cv_seed)[model_name]
        model.fit(X[train_idx], y[train_idx])
        y_pred_oof.extend(model.predict(X[test_idx]))
        y_true_oof.extend(y[test_idx])
    return r_squared(np.array(y_true_oof), np.array(y_pred_oof))


def main():
    d1 = pd.read_csv("dataset1.csv")
    d2 = pd.read_csv("dataset2.csv")

    X1 = d1[FEATURE_COLUMNS].values.astype(float)
    y1 = d1["Effort"].values.astype(float)
    X2_full = d2[FEATURE_COLUMNS].values.astype(float)
    y2_full = d2["Effort"].values.astype(float)

    rows = []
    for model_name in MODEL_NAMES:
        # Full-sample R^2 for both datasets (5 CV seeds, matches run_cv.py)
        d1_full_r2 = np.mean([cv_r2(X1, y1, model_name, s) for s in SEEDS])
        d2_full_r2 = np.mean([cv_r2(X2_full, y2_full, model_name, s) for s in SEEDS])

        # Subsampled Dataset 2 (N=50), 10 independent draws
        subsample_r2s = []
        for sub_seed in SUBSAMPLE_SEEDS:
            sub = d2.sample(n=50, random_state=sub_seed)
            Xs = sub[FEATURE_COLUMNS].values.astype(float)
            ys = sub["Effort"].values.astype(float)
            r2_this_sub = np.mean([cv_r2(Xs, ys, model_name, s) for s in SEEDS])
            subsample_r2s.append(r2_this_sub)

        subsample_r2s = np.array(subsample_r2s)
        rows.append({
            "Model": model_name,
            "Dataset1_full_R2": round(d1_full_r2, 3),
            "Dataset2_full_R2": round(d2_full_r2, 3),
            "Dataset2_subsampled_mean": round(subsample_r2s.mean(), 3),
            "Dataset2_subsampled_min": round(subsample_r2s.min(), 3),
            "Dataset2_subsampled_max": round(subsample_r2s.max(), 3),
            "Dataset2_subsampled_SD": round(subsample_r2s.std(ddof=1), 3),
        })
        print(f"{model_name} done.")

    table20 = pd.DataFrame(rows)
    table20.to_csv("table20.csv", index=False)
    print()
    print(table20.to_string(index=False))


if __name__ == "__main__":
    main()
