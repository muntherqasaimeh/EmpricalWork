"""
descriptive_stats.py
----------------------
Reproduces Table 16 (descriptive statistics of the two datasets),
including the Effort Std Dev and Effort CV columns.

Usage:
    python descriptive_stats.py
"""
import pandas as pd


def describe(df, label, n_projects):
    effort = df["Effort"]
    cfp = df["CFP"]
    row = {
        "Dataset": label,
        "No. projects": n_projects,
        "Effort Min": effort.min(),
        "Effort Max": effort.max(),
        "Effort Avg": round(effort.mean(), 3),
        "Effort Median": effort.median(),
        "Effort Std Dev": round(effort.std(ddof=1), 3),
        "Effort CV": round(effort.std(ddof=1) / effort.mean(), 3),
        "CFP Min": cfp.min(),
        "CFP Max": cfp.max(),
        "CFP Avg": round(cfp.mean(), 2),
        "CFP Median": cfp.median(),
    }
    return row


def main():
    d1 = pd.read_csv("dataset1.csv")
    d2 = pd.read_csv("dataset2.csv")

    rows = [
        describe(d1, "Dataset 1", 50),
        describe(d2, "Dataset 2", 100),
    ]
    table16 = pd.DataFrame(rows)
    table16.to_csv("table16.csv", index=False)
    print(table16.to_string(index=False))


if __name__ == "__main__":
    main()
