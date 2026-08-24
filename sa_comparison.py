"""
sa_comparison.py
------------------
Reproduces Table 19 (SA comparison across all 11 models, both
datasets, with R^2 alongside). Requires table18_dataset*.csv and
table17_dataset*.csv from run_cv.py to already exist -- run
`python run_cv.py` first.

Usage:
    python run_cv.py          # generates the CSVs this script reads
    python sa_comparison.py
"""
import pandas as pd


def main():
    t17_d1 = pd.read_csv("table17_dataset1.csv")
    t17_d2 = pd.read_csv("table17_dataset2.csv")
    t18_d1 = pd.read_csv("table18_dataset1.csv")
    t18_d2 = pd.read_csv("table18_dataset2.csv")

    r2_d1 = dict(zip(t17_d1["Model"], t17_d1["R2_mean"]))
    r2_d2 = dict(zip(t17_d2["Model"], t17_d2["R2_mean"]))

    t18_d1 = t18_d1.sort_values("SA_mean", ascending=False)

    rows = []
    for _, row in t18_d1.iterrows():
        m = row["Model"]
        d2_row = t18_d2[t18_d2["Model"] == m].iloc[0]
        rows.append({
            "Model": m,
            "SA_Dataset1_mean": round(row["SA_mean"], 3),
            "SA_Dataset1_lo": round(row["SA_lo"], 3),
            "SA_Dataset1_hi": round(row["SA_hi"], 3),
            "R2_Dataset1": round(r2_d1[m], 3),
            "SA_Dataset2_mean": round(d2_row["SA_mean"], 3),
            "SA_Dataset2_lo": round(d2_row["SA_lo"], 3),
            "SA_Dataset2_hi": round(d2_row["SA_hi"], 3),
            "R2_Dataset2": round(r2_d2[m], 3),
        })

    table19 = pd.DataFrame(rows)
    table19.to_csv("table19.csv", index=False)
    print(table19.to_string(index=False))


if __name__ == "__main__":
    main()
