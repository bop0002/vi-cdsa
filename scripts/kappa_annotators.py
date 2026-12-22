"""Cohen's Kappa of the 3 human annotators (data/kappa/annotator_*.csv, 1000 rows, disjoint subsets)
against the current dataset labels and against Gemini. Writes results/metrics/kappa_report.csv.

    python -X utf8 scripts/kappa_annotators.py
"""
import glob

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score as ck

PARQUET_SPLITS = [f"data/processed/{dom}_{sp}.parquet" for dom in ("A", "B") for sp in ("train", "val", "test")]
ds = pd.concat([pd.read_parquet(p, columns=["id", "domain", "label"]) for p in PARQUET_SPLITS], ignore_index=True)
gem = pd.concat([pd.read_json(f, lines=True) for f in sorted(glob.glob("data/kappa/results/*.jsonl"))])
gem = gem[["id", "label"]].rename(columns={"label": "gemini"})
human = pd.concat([pd.read_csv(f"data/kappa/annotator_{i}.csv").assign(annotator=i) for i in (1, 2, 3)])
d = human[["id", "label", "annotator"]].rename(columns={"label": "human"}).merge(ds, on="id").merge(gem, on="id")
assert len(d) == len(human) == 1000, f"lost rows when joining: {len(d)}/{len(human)}"

rng = np.random.default_rng(0)


def scores(g, col):
    a, b = g["human"].to_numpy(), g[col].to_numpy()
    boot = [ck(a[i], b[i]) for i in (rng.integers(0, len(a), len(a)) for _ in range(1000))]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return len(a), round((a == b).mean() * 100, 1), round(ck(a, b), 3), round(ck(a, b, weights="linear"), 3), round(lo, 3), round(hi, 3)


groups = [("tất cả", d)] + [(f"annotator={k}", g) for k, g in d.groupby("annotator")] + [(f"domain={k}", g) for k, g in d.groupby("domain")]
rows = [(name_col, name, *scores(g, col)) for col, name_col in (("label", "dataset"), ("gemini", "gemini")) for name, g in groups]
report = pd.DataFrame(rows, columns=["so_voi", "nhom", "n", "agree_%", "kappa", "kappa_w", "ci_low", "ci_high"])
print(report.to_string(index=False))
report.to_csv("results/metrics/kappa_report.csv", index=False, encoding="utf-8-sig")
