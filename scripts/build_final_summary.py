"""Consolidate TV1 (EDA), TV2 (Baseline), and TV3 (PhoBERT) results on dataset dfe212c."""
import io
import logging
import subprocess
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
from matplotlib.axes import Axes
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
LOGGER = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
BASELINE_BRANCH = "experiment/baseline-natural-data"
BASELINE_PREFIX = "results/baseline_dfe212c/metrics"
N_TEST_SAMPLES = 6393
SCENARIO_ORDER = ["A -> A", "B -> B", "A -> B", "B -> A"]
DIRECTIONS = ["A -> B", "B -> A"]
MODEL_ORDER = [
    "TF-IDF + Logistic Regression",
    "TF-IDF + LinearSVC",
    "PhoBERT (Cross-Entropy)",
    "PhoBERT (Focal Loss)",
]
MODEL_COLORS = ["#6baed6", "#3182bd", "#fd8d3c", "#e6550d"]
BASELINE_MODEL_MAP = {
    "logistic_regression": "TF-IDF + Logistic Regression",
    "linear_svc": "TF-IDF + LinearSVC",
}
PHOBERT_LOSS_MAP = {
    "cross_entropy": "PhoBERT (Cross-Entropy)",
    "focal": "PhoBERT (Focal Loss)",
}


def read_baseline_csv(filename: str) -> pd.DataFrame:
    """Read baseline CSV from local folder if merged, else from git branch."""
    local_path = ROOT / BASELINE_PREFIX / filename
    if local_path.exists():
        return pd.read_csv(local_path)
    raw = subprocess.check_output(
        ["git", "show", f"{BASELINE_BRANCH}:{BASELINE_PREFIX}/{filename}"],
        cwd=ROOT,
        text=True,
        encoding="utf-8",
    )
    return pd.read_csv(io.StringIO(raw))


def load_baseline_rows() -> List[Dict[str, object]]:
    """Extract natural test-set metrics for Logistic Regression and LinearSVC."""
    summary = read_baseline_csv("summary.csv")
    per_class = read_baseline_csv("per_class.csv")
    summary = summary[summary["split"] == "test"]
    per_class = per_class[per_class["split"] == "test"]

    rows: List[Dict[str, object]] = []
    for _, r in summary.iterrows():
        sub = per_class[
            (per_class["model"] == r["model"])
            & (per_class["train_domain"] == r["train_domain"])
            & (per_class["test_domain"] == r["test_domain"])
        ].set_index("label")["f1-score"]
        rows.append({
            "model": BASELINE_MODEL_MAP[str(r["model"])],
            "train_domain": str(r["train_domain"]),
            "test_domain": str(r["test_domain"]),
            "scenario": f"{r['train_domain']} -> {r['test_domain']}",
            "type": "In-domain" if r["train_domain"] == r["test_domain"] else "Cross-domain",
            "n_test": int(r["n_test"]),
            "macro_f1": float(r["macro_f1"]),
            "accuracy": float(r["accuracy"]),
            "f1_negative": float(sub.loc[0]),
            "f1_neutral": float(sub.loc[1]),
            "f1_positive": float(sub.loc[2]),
        })
    return rows


def load_phobert_rows() -> List[Dict[str, object]]:
    """Extract natural test-set metrics for PhoBERT Cross-Entropy and Focal Loss."""
    df = pd.read_csv(ROOT / "results/metrics/phobert_results.csv")
    rows: List[Dict[str, object]] = []
    for _, r in df.iterrows():
        src_dom, tgt_dom = str(r["scenario"]).split(" -> ")
        rows.append({
            "model": PHOBERT_LOSS_MAP[str(r["loss_type"])],
            "train_domain": src_dom,
            "test_domain": tgt_dom,
            "scenario": str(r["scenario"]),
            "type": str(r["type"]),
            "n_test": N_TEST_SAMPLES,
            "macro_f1": float(r["macro_f1"]),
            "accuracy": float(r["accuracy"]),
            "f1_negative": float(r["f1_negative"]),
            "f1_neutral": float(r["f1_neutral"]),
            "f1_positive": float(r["f1_positive"]),
        })
    return rows


def compute_drops(comp_df: pd.DataFrame) -> pd.DataFrame:
    """Compute Performance Drop = In-domain Macro-F1 - Cross-domain Macro-F1."""
    drop_rows: List[Dict[str, object]] = []
    for model in MODEL_ORDER:
        sub = comp_df[comp_df["model"] == model].set_index("scenario")
        for src, tgt in (("A", "B"), ("B", "A")):
            in_f1 = float(sub.loc[f"{src} -> {src}", "macro_f1"])
            cr_f1 = float(sub.loc[f"{src} -> {tgt}", "macro_f1"])
            drop_rows.append({
                "model": model,
                "direction": f"{src} -> {tgt}",
                "in_domain_macro_f1": in_f1,
                "cross_domain_macro_f1": cr_f1,
                "performance_drop": in_f1 - cr_f1,
            })
    return pd.DataFrame(drop_rows)


def _plot_macro_f1(ax: Axes, comp_df: pd.DataFrame) -> None:
    """Render grouped bar chart of Macro-F1 across 4 scenarios."""
    x = np.arange(len(SCENARIO_ORDER))
    width = 0.2
    for idx, (model, color) in enumerate(zip(MODEL_ORDER, MODEL_COLORS)):
        sub = comp_df[comp_df["model"] == model].set_index("scenario")
        vals = [float(sub.loc[sc, "macro_f1"]) for sc in SCENARIO_ORDER]
        offset = (idx - 1.5) * width
        bars = ax.bar(x + offset, vals, width, label=model, color=color, edgecolor="white")
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.014, f"{val:.2f}",
                    ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_title("So sánh Macro-F1 của 4 mô hình (Test gốc, n=6.393)", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["A -> A\n(In-domain)", "B -> B\n(In-domain)", "A -> B\n(Cross-domain)", "B -> A\n(Cross-domain)"])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Macro-F1 Score")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", ncol=2, fontsize=8.5, frameon=True)


def _plot_drop(ax: Axes, drop_df: pd.DataFrame) -> None:
    """Render grouped bar chart of Performance Drop for A->B and B->A."""
    xd = np.arange(len(DIRECTIONS))
    width = 0.2
    for idx, (model, color) in enumerate(zip(MODEL_ORDER, MODEL_COLORS)):
        sub = drop_df[drop_df["model"] == model].set_index("direction")
        vals = [float(sub.loc[d, "performance_drop"]) for d in DIRECTIONS]
        offset = (idx - 1.5) * width
        bars = ax.bar(xd + offset, vals, width, label=model, color=color, edgecolor="white")
        for bar, val in zip(bars, vals):
            va = "bottom" if val >= 0 else "top"
            pad = 0.008 if val >= 0 else -0.008
            ax.text(bar.get_x() + bar.get_width() / 2, val + pad, f"{val:+.2f}",
                    ha="center", va=va, fontsize=8, fontweight="bold")
    ax.axhline(0, color="black", linewidth=0.9)
    ax.set_title("Performance Drop (In-domain - Cross-domain)", fontsize=12, fontweight="bold")
    ax.set_xticks(xd)
    ax.set_xticklabels(["A -> B\n(Sách -> Nhà hàng)", "B -> A\n(Nhà hàng -> Sách)"])
    ax.set_ylim(-0.09, 0.26)
    ax.set_ylabel("Macro-F1 Drop (thấp hơn = tốt hơn)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)


def plot_comparison(comp_df: pd.DataFrame, drop_df: pd.DataFrame, out_path: Path) -> None:
    """Plot 2-panel Macro-F1 comparison and Performance Drop chart."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.8), gridspec_kw={"width_ratios": [1.45, 1.0]})
    _plot_macro_f1(ax1, comp_df)
    _plot_drop(ax2, drop_df)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    """Build consolidated CSV metrics and comparison chart on dataset dfe212c."""
    rows = load_baseline_rows() + load_phobert_rows()
    comp_df = pd.DataFrame(rows)
    comp_df["model"] = pd.Categorical(comp_df["model"], categories=MODEL_ORDER, ordered=True)
    comp_df["scenario"] = pd.Categorical(comp_df["scenario"], categories=SCENARIO_ORDER, ordered=True)
    comp_df = comp_df.sort_values(["scenario", "model"]).reset_index(drop=True)

    drop_df = compute_drops(comp_df)

    comp_csv = ROOT / "results/metrics/final_model_comparison.csv"
    drop_csv = ROOT / "results/metrics/final_performance_drop.csv"
    fig_path = ROOT / "results/figures/final_model_comparison.png"

    comp_df.to_csv(comp_csv, index=False)
    drop_df.to_csv(drop_csv, index=False)
    plot_comparison(comp_df, drop_df, fig_path)

    LOGGER.info("Saved %s (%d rows)", comp_csv.name, len(comp_df))
    LOGGER.info("Saved %s (%d rows)", drop_csv.name, len(drop_df))
    LOGGER.info("Saved %s", fig_path.name)


if __name__ == "__main__":
    main()
