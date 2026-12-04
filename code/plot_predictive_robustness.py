"""Render the retained comparison figures and Markdown tables from saved metrics."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from benchmark_predictive_robustness import METHODS, OUTPUT

LABELS = {"pooled_ols": "Pooled OLS", "pooled_lasso": "Pooled lasso", "mixed_effects": "Mixed-effects",
          "anchor_regression": "Anchor regression", "coco_cmaes": "CoCo-CMA-ES (ours)"}
COLORS = dict(zip(METHODS, ["#436580", "#bd842f", "#89977c", "#80665b", "#b03a32"]))


def style():
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})


def save(fig, path, *, show_round=False):
    if show_round:
        fig.suptitle(path.parent.parent.name.replace("_", " ").capitalize(), fontsize=11)
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_metrics(root, stage, protocol, intervals):
    frame = pd.read_csv(root / stage / "metrics_ci.csv")
    frame = frame.loc[(frame.block_weeks == 13) & (frame.protocol == protocol)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, metric, title in zip(axes, ["overall_rmse", "worst_country_rmse"],
                                ["Overall RMSE", "Worst observed country RMSE"]):
        part = frame.loc[frame.metric.eq(metric)].set_index("method").loc[METHODS]
        for i, (method, row) in enumerate(part.iterrows()):
            if intervals:
                ax.hlines(i, row.ci_low, row.ci_high, color=COLORS[method], lw=2)
            ax.scatter(row.estimate, i, color=COLORS[method], s=35, zorder=3)
        ax.set_yticks(range(len(METHODS)), [LABELS[m] for m in METHODS])
        ax.invert_yaxis()
        ax.set(title=title, xlabel="Subscriptions")
        ax.grid(axis="x", alpha=.18)
        ax.margins(y=.2)
    save(fig, root / stage / f"metrics_{protocol}")


def plot_b(root, methods=None, filename="training_country_diversity", *, show_round=False):
    methods = METHODS if methods is None else list(methods)
    if not methods or any(method not in METHODS for method in methods):
        raise ValueError("Select at least one known benchmark method")
    frame = pd.read_csv(root / "B/metrics_ci.csv")
    frame = frame.loc[frame.block_weeks == 13]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for ax, metric, title in zip(axes, ["overall_rmse", "worst_country_rmse"],
                               ["Mean overall RMSE", "Mean worst observed country RMSE"]):
        for i, method in enumerate(methods):
            sub = frame.loc[(frame.method == method) & (frame.metric == metric)].sort_values("k")
            if sub.k.tolist() != [3, 4, 6, 8]:
                raise ValueError(f"Missing or duplicate diversity results: {method}, {metric}")
            x = sub.k.to_numpy() + (i - (len(methods) - 1) / 2) * 0.045
            ax.plot(x, sub.estimate, marker="o", ms=4, color=COLORS[method], label=LABELS[method])
            ax.vlines(x, sub.ci_low, sub.ci_high, color=COLORS[method], alpha=0.65)
        ax.set_xticks([3, 4, 6, 8])
        ax.set_xlabel("Number of training countries")
        ax.set_ylabel("Subscriptions (log scale)")
        ax.set_yscale("log")
        if len(methods) < len(METHODS):
            # Retain the full comparison's vertical range in a method-only view.
            all_methods = frame.loc[frame.metric == metric]
            low, high = np.log([all_methods.ci_low.min(), all_methods.ci_high.max()])
            padding = 0.05 * (high - low)
            ax.set_ylim(np.exp(low - padding), np.exp(high + padding))
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.18)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=min(3, len(methods)), frameon=False)
    save(fig, root / "B" / filename, show_round=show_round)


def metric_table(frame, intervals=False):
    headers = ["| Method | Overall RMSE | Worst-country RMSE |", "|---|---:|---:|"]
    for method in METHODS:
        values = []
        for metric in ["overall_rmse", "worst_country_rmse"]:
            row = frame.loc[frame.method.eq(method) & frame.metric.eq(metric)].iloc[0]
            value = f"{row.estimate:,.0f}"
            if intervals:
                value += f" [{row.ci_low:,.0f}, {row.ci_high:,.0f}]"
            values.append(value)
        headers.append(f"| {LABELS[method]} | " + " | ".join(values) + " |")
    return "\n".join(headers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT / "round_beta")
    args = parser.parse_args()
    style()
    for stage in ["A", "B", "C"]:
        source = args.root / stage / "metrics_ci.csv"
        if not source.exists():
            continue
        frame = pd.read_csv(source).query("block_weeks == 13")
        if stage == "B":
            plot_b(args.root, methods=["coco_cmaes"])
            continue
        for protocol, part in frame.groupby("protocol", sort=False):
            intervals = stage == "C"
            text = ["# " + protocol.replace("_", " ").title(), "",
                    metric_table(part, intervals), "",
                    "Errors are in subscription units; lower is better. Point rankings are not significance tests."]
            if intervals:
                text += ["Brackets show separate 95% calendar-block intervals, conditional on fitted models and observed countries."]
            (args.root / stage / f"{protocol}.md").write_text("\n".join(text) + "\n")
            if stage == "C" or protocol == "leave_one_country_out":
                plot_metrics(args.root, stage, protocol, intervals)


if __name__ == "__main__":
    main()
