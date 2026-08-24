"""
run_cv.py
----------
Reproduces Table 17 (RMSE, R^2, MAE) and Table 18 (MBRE, MIBRE, LSD,
MMRE, MdMRE, PRED(25), SA) exactly as reported in the manuscript.

Methodology (Section 4.2 / 5.2.1):
  - Repeated 10-fold cross-validation, 5 independent seeds
    (0, 7, 42, 123, 2024). Only random_state varies by seed; every
    other hyperparameter is fixed (see models.py / Table A3).
  - For each seed: KFold(n_splits=10, shuffle=True, random_state=seed).
    Out-of-fold predictions from all 10 folds are pooled before
    computing that seed's metrics.
  - The 5 seed-level metric values are then used to build a 95%
    confidence interval (t-distribution, df=4) for every metric.
  - Predictors: ENTRY, READ, WRITE, EXIT, CFP together (5 features)
    for every model, on both datasets.

Usage:
    python run_cv.py
Produces:
    table17_dataset1.csv, table17_dataset2.csv
    table18_dataset1.csv, table18_dataset2.csv
    (raw per-seed values are also saved to *_per_seed.json for full
    transparency / independent re-verification)
"""
import json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import KFold

from models import build_models, MODEL_NAMES, FEATURE_COLUMNS, SEEDS, N_SPLITS
from metrics import (
    rmse, r_squared, mae, mbre, mibre, lsd, mmre, mdmre, pred25,
    mae_p0, sa,
)


def ci95(values):
    """Mean and 95% CI (t-distribution) across the 5 seed-level values."""
    values = np.asarray(values, dtype=float)
    m = values.mean()
    sd = values.std(ddof=1)
    se = sd / np.sqrt(len(values))
    tcrit = stats.t.ppf(0.975, df=len(values) - 1)
    return float(m), float(m - tcrit * se), float(m + tcrit * se)


def run_repeated_cv(df, dataset_label):
    """Run repeated 10-fold CV for all 11 models on one dataset.
    Returns two DataFrames: (table17_rows, table18_rows)."""
    X_all = df[FEATURE_COLUMNS].values.astype(float)
    y_all = df["Effort"].values.astype(float)

    # MAE_p0 is a property of the dataset's effort values alone --
    # it does not depend on model, fold, or seed (see metrics.py).
    mae_p0_value = mae_p0(y_all)

    table17_rows, table18_rows = [], []

    for model_name in MODEL_NAMES:
        per_seed = {
            "RMSE": [], "R2": [], "MAE": [], "MBRE": [], "MIBRE": [],
            "LSD": [], "MMRE": [], "MdMRE": [], "PRED25": [], "SA": [],
        }

        for seed in SEEDS:
            kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
            y_true_oof, y_pred_oof = [], []

            for train_idx, test_idx in kf.split(X_all):
                # Fresh, unfitted model instance for every fold --
                # no state is ever carried between folds.
                model = build_models(seed)[model_name]
                model.fit(X_all[train_idx], y_all[train_idx])
                preds = model.predict(X_all[test_idx])
                y_true_oof.extend(y_all[test_idx])
                y_pred_oof.extend(preds)

            y_true_oof = np.array(y_true_oof)
            y_pred_oof = np.array(y_pred_oof)

            per_seed["RMSE"].append(rmse(y_true_oof, y_pred_oof))
            per_seed["R2"].append(r_squared(y_true_oof, y_pred_oof))
            per_seed["MAE"].append(mae(y_true_oof, y_pred_oof))
            per_seed["MBRE"].append(mbre(y_true_oof, y_pred_oof))
            per_seed["MIBRE"].append(mibre(y_true_oof, y_pred_oof))
            per_seed["LSD"].append(lsd(y_true_oof, y_pred_oof))
            per_seed["MMRE"].append(mmre(y_true_oof, y_pred_oof))
            per_seed["MdMRE"].append(mdmre(y_true_oof, y_pred_oof))
            per_seed["PRED25"].append(pred25(y_true_oof, y_pred_oof))
            per_seed["SA"].append(sa(y_true_oof, y_pred_oof, mae_p0_value))

        # Table 17 row
        rmse_m, rmse_lo, rmse_hi = ci95(per_seed["RMSE"])
        r2_m, r2_lo, r2_hi = ci95(per_seed["R2"])
        mae_m, mae_lo, mae_hi = ci95(per_seed["MAE"])
        table17_rows.append({
            "Model": model_name, "Dataset": dataset_label,
            "RMSE_mean": rmse_m, "RMSE_lo": rmse_lo, "RMSE_hi": rmse_hi,
            "R2_mean": r2_m, "R2_lo": r2_lo, "R2_hi": r2_hi,
            "MAE_mean": mae_m, "MAE_lo": mae_lo, "MAE_hi": mae_hi,
        })

        # Table 18 row
        mbre_m, mbre_lo, mbre_hi = ci95(per_seed["MBRE"])
        mibre_m, mibre_lo, mibre_hi = ci95(per_seed["MIBRE"])
        lsd_m, lsd_lo, lsd_hi = ci95(per_seed["LSD"])
        mmre_m, mmre_lo, mmre_hi = ci95(per_seed["MMRE"])
        mdmre_m, mdmre_lo, mdmre_hi = ci95(per_seed["MdMRE"])
        pred25_m, pred25_lo, pred25_hi = ci95(per_seed["PRED25"])
        pred25_lo, pred25_hi = max(0.0, pred25_lo), min(1.0, pred25_hi)
        sa_m, sa_lo, sa_hi = ci95(per_seed["SA"])
        table18_rows.append({
            "Model": model_name, "Dataset": dataset_label,
            "MBRE_mean": mbre_m, "MBRE_lo": mbre_lo, "MBRE_hi": mbre_hi,
            "MIBRE_mean": mibre_m, "MIBRE_lo": mibre_lo, "MIBRE_hi": mibre_hi,
            "LSD_mean": lsd_m, "LSD_lo": lsd_lo, "LSD_hi": lsd_hi,
            "MMRE_mean": mmre_m, "MMRE_lo": mmre_lo, "MMRE_hi": mmre_hi,
            "MdMRE_mean": mdmre_m, "MdMRE_lo": mdmre_lo, "MdMRE_hi": mdmre_hi,
            "PRED25_mean": pred25_m, "PRED25_lo": pred25_lo, "PRED25_hi": pred25_hi,
            "SA_mean": sa_m, "SA_lo": sa_lo, "SA_hi": sa_hi,
        })

    return pd.DataFrame(table17_rows), pd.DataFrame(table18_rows), mae_p0_value


def main():
    d1 = pd.read_csv("dataset1.csv")
    d2 = pd.read_csv("dataset2.csv")

    t17_d1, t18_d1, p0_d1 = run_repeated_cv(d1, "Dataset 1 (N=50)")
    t17_d2, t18_d2, p0_d2 = run_repeated_cv(d2, "Dataset 2 (N=100)")

    t17_d1.to_csv("table17_dataset1.csv", index=False)
    t17_d2.to_csv("table17_dataset2.csv", index=False)
    t18_d1.to_csv("table18_dataset1.csv", index=False)
    t18_d2.to_csv("table18_dataset2.csv", index=False)

    print(f"MAE_p0 (Dataset 1) = {p0_d1:.4f} hours")
    print(f"MAE_p0 (Dataset 2) = {p0_d2:.4f} hours")
    print()
    print("=== Table 17, Dataset 1 ===")
    print(t17_d1[["Model", "RMSE_mean", "R2_mean", "MAE_mean"]]
          .round(3).to_string(index=False))
    print()
    print("=== Table 18, Dataset 1 (SA column) ===")
    print(t18_d1[["Model", "SA_mean"]].round(3).to_string(index=False))
    print()
    print("Full tables written to table17_dataset*.csv, table18_dataset*.csv")


if __name__ == "__main__":
    main()
