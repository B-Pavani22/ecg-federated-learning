"""
scripts/results_summary.py
===========================
Generates final result tables and figures from all experiment outputs.

Reads all test_metrics.json and final_metrics.json files from results/,
produces:
  - results/metrics.csv          – aggregated CSV
  - results/tables/summary.md    – Markdown table
  - results/figures/             – all comparison plots

Usage:
  python scripts/results_summary.py --results_dir results/
"""

import argparse
import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("results_summary")

METHODS = ["local_only", "fedavg", "fedprox", "fedbn", "ditto", "proposed", "centralized"]
RARE_CLASSES = ["I-AVB", "LBBB", "PAC", "PVC", "STD", "STE"]
ALL_CLASSES = ["NSR", "AF", "I-AVB", "LBBB", "RBBB", "PAC", "PVC", "STD", "STE"]


def collect_metrics(results_dir: Path) -> pd.DataFrame:
    records = []
    for json_file in results_dir.rglob("*.json"):
        if "history" in json_file.name:
            continue
        try:
            with open(json_file) as f:
                data = json.load(f)
            if "macro_f1" not in data and "macro_f1_mean" in data:
                data["macro_f1"] = data["macro_f1_mean"]
            records.append(data)
        except Exception as e:
            log.warning("Could not read %s: %s", json_file, e)

    if not records:
        log.error("No metric JSON files found in %s", results_dir)
        return pd.DataFrame()

    return pd.DataFrame(records)


def plot_macro_f1_comparison(df: pd.DataFrame, out_dir: Path) -> None:
    if "macro_f1" not in df.columns:
        return
    methods_in_data = df["method"].unique()
    ordered = [m for m in METHODS if m in methods_in_data]
    if not ordered:
        ordered = list(methods_in_data)

    summary = (
        df.groupby("method")["macro_f1"]
        .agg(["mean", "std"])
        .reindex(ordered)
        .dropna()
    )

    if summary.empty:
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["tab:green" if m == "proposed" else
              "tab:red" if m == "centralized" else "steelblue"
              for m in summary.index]
    ax.barh(summary.index, summary["mean"], xerr=summary["std"],
            capsize=5, color=colors, edgecolor="black")
    ax.set_xlabel("Macro-F1 (mean ± std, 3 seeds)")
    ax.set_title("Method Comparison – Macro-F1")
    ax.set_xlim(0, 1.0)
    ax.axvline(0.5, color="gray", linestyle="--", linewidth=0.8)
    plt.tight_layout()
    plt.savefig(out_dir / "macro_f1_comparison.png", dpi=150)
    plt.close()


def plot_rare_class_recall_bars(df: pd.DataFrame, out_dir: Path) -> None:
    rare_recall_cols = [f"recall_{c}" for c in RARE_CLASSES if f"recall_{c}" in df.columns]
    if not rare_recall_cols:
        return

    df["rare_recall"] = df[rare_recall_cols].mean(axis=1)
    summary = df.groupby("method")["rare_recall"].agg(["mean", "std"])

    methods_in_data = df["method"].unique()
    ordered = [m for m in METHODS if m in methods_in_data]
    summary = summary.reindex(ordered).dropna()
    if summary.empty:
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["tab:green" if m == "proposed" else
              "tab:red" if m == "centralized" else "tab:orange"
              for m in summary.index]
    ax.bar(summary.index, summary["mean"], yerr=summary["std"],
           capsize=4, color=colors, edgecolor="black")
    ax.set_ylabel("Mean Rare-Class Recall (mean ± std)")
    ax.set_title("Rare-Class Recall by Method")
    ax.set_ylim(0, 1.0)
    ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    plt.savefig(out_dir / "rare_class_recall_bars.png", dpi=150)
    plt.close()


def build_markdown_table(df: pd.DataFrame) -> str:
    if df.empty or "macro_f1" not in df.columns:
        return "No data available."

    agg_dict = {
        "macro_f1_mean": ("macro_f1", "mean"),
        "macro_f1_std": ("macro_f1", "std"),
    }
    if "rare_class_recall" in df.columns:
        agg_dict["rare_recall_mean"] = ("rare_class_recall", "mean")

    summary = (
        df.groupby("method")
        .agg(**agg_dict)
        .reset_index()
        .sort_values("macro_f1_mean", ascending=False)
    )

    lines = [
        "| Method | Macro-F1 (mean ± std) | Rare-Class Recall |",
        "|--------|----------------------|-------------------|",
    ]
    for _, row in summary.iterrows():
        f1 = f"{row['macro_f1_mean']:.4f} ± {row['macro_f1_std']:.4f}"
        rare = f"{row.get('rare_recall_mean', 0.0):.4f}" if 'rare_recall_mean' in row else "N/A"
        lines.append(f"| {row['method']} | {f1} | {rare} |")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Generate results summary")
    parser.add_argument("--results_dir", default="results/")
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent
    results_dir = project_root / args.results_dir

    fig_dir = results_dir / "figures"
    table_dir = results_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    df = collect_metrics(results_dir)
    if df.empty:
        log.warning("No results found. Run experiments first.")
        return

    df.to_csv(results_dir / "metrics.csv", index=False)
    plot_macro_f1_comparison(df, fig_dir)
    plot_rare_class_recall_bars(df, fig_dir)

    md = build_markdown_table(df)
    (table_dir / "summary.md").write_text(md)
    print("\n" + md)


if __name__ == "__main__":
    main()
