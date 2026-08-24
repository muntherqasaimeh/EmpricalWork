"""
figure4_ecdf.py
-----------------
Reproduces Figure 4 (ECDF of Test Accuracy R^2 and Standardized
Accuracy SA across the two datasets, 11 models). Requires
table17_dataset*.csv and table18_dataset*.csv from run_cv.py.

Usage:
    python run_cv.py
    python figure4_ecdf.py
Produces:
    figure4_ecdf.png
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def ecdf(values):
    x = np.sort(values)
    y = np.arange(1, len(x) + 1) / len(x)
    return x, y


def main():
    t17_d1 = pd.read_csv("table17_dataset1.csv")
    t17_d2 = pd.read_csv("table17_dataset2.csv")
    t18_d1 = pd.read_csv("table18_dataset1.csv")
    t18_d2 = pd.read_csv("table18_dataset2.csv")

    r2_1, r2_2 = t17_d1["R2_mean"].values, t17_d2["R2_mean"].values
    sa_1, sa_2 = t18_d1["SA_mean"].values, t18_d2["SA_mean"].values

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    x1, y1 = ecdf(r2_1); x2, y2 = ecdf(r2_2)
    axes[0].step(x1, y1, where="post", label="Dataset 1 (N=50)", color="#c0392b", linewidth=2)
    axes[0].step(x2, y2, where="post", label="Dataset 2 (N=100)", color="#2e6da4", linewidth=2)
    axes[0].set_xlabel("Test Accuracy (R\u00b2)")
    axes[0].set_ylabel("ECDF")
    axes[0].set_title("ECDF of Test Accuracy (R\u00b2) across 11 models")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    x1s, y1s = ecdf(sa_1); x2s, y2s = ecdf(sa_2)
    axes[1].step(x1s, y1s, where="post", label="Dataset 1 (N=50)", color="#c0392b", linewidth=2)
    axes[1].step(x2s, y2s, where="post", label="Dataset 2 (N=100)", color="#2e6da4", linewidth=2)
    axes[1].set_xlabel("Standardized Accuracy (SA)")
    axes[1].set_ylabel("ECDF")
    axes[1].set_title("ECDF of Standardized Accuracy (SA) across 11 models")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("figure4_ecdf.png", dpi=200, bbox_inches="tight")
    print("Saved figure4_ecdf.png")
    print(f"SA range Dataset 1: {sa_1.min():.3f} - {sa_1.max():.3f}")
    print(f"SA range Dataset 2: {sa_2.min():.3f} - {sa_2.max():.3f}")


if __name__ == "__main__":
    main()
