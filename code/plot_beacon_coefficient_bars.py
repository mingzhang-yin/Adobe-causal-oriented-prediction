#!/usr/bin/env python3
"""Plot the retained training-fit coefficients; never use full-sample refits."""

from __future__ import annotations

import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from common import (RESULTS_DIR, SAMPLE_TO_FILE, describe_feature, load_option_a_panel,
                    source_key, write_json)
from benchmark_beacon_predictors import METHODS, TARGET

LABELS = ["Pooled OLS", "Pooled lasso", "Mixed-effects", "Anchor regression", "CoCo-CMA-ES (ours)"]


def load_comparison():
    source = RESULTS_DIR / "beacon_predictors/main"
    config = json.loads((source / "config.json").read_text())
    panel_path = SAMPLE_TO_FILE["main"]
    assert hashlib.sha256(panel_path.read_bytes()).hexdigest() == config["fingerprints"][source_key(panel_path)]
    _, train_countries, test_countries = config["protocols"]["balanced_a"][0]
    panel = load_option_a_panel("main")
    train = panel.loc[panel.country.isin(train_countries)]
    test = panel.loc[panel.country.isin(test_countries)].set_index("row_id")
    features = config["bases"]["full25"] + config["additions"]["status_post"]
    x_sd = train[features].std(ddof=0)
    y_sd = train[TARGET].std(ddof=0)
    rows = []
    for method in METHODS:
        path = source / "fits" / f"{TARGET}__full25__status_post__balanced_a__balanced_a__{method}.json"
        fit = json.loads(path.read_text())
        assert fit["diagnostics"]["train_countries"] == train_countries
        pred = pd.DataFrame(fit["predictions"]).set_index("row_id")
        assert pred.index.is_unique and set(pred.index) == set(test.index)
        raw = fit["coefficients"]
        observed = test.loc[pred.index]
        reconstructed = raw["intercept"] + observed[features].to_numpy(dtype=float) @ np.array([raw[f] for f in features])
        np.testing.assert_allclose(pred.y_true, observed[TARGET])
        np.testing.assert_allclose(pred.y_pred, reconstructed, rtol=1e-8, atol=1e-5)
        for term in features:
            rows.append({"method": method, "addition": "status_post", "term": term,
                         "description": describe_feature(term), "raw_coefficient": raw[term],
                         "standardized_coefficient": raw[term] * x_sd[term] / y_sd})
    return pd.DataFrame(rows)


def plot_coefficients(frame, limits, output):
    groups = [
        ("Brand + creation spend\n(channels or creation label)", "brand_media_hybrid_spend_lag"),
        ("Demand Progression\n(Adobe funnel category)", "dp_spend_funnel_lag"),
        ("Demand Conversion\n(Adobe funnel category)", "dconv_spend_funnel_lag"),
        ("Product activity\n(Acrobat)", "acrobat_product_"),
        ("Promotion counts\n(snapshot-based)", "snapshot_"),
        ("Fiscal quarter\n(relative to Q1)", "quarter_"),
        ("Fiscal year\n(relative to 2023)", "fiscal_year_"),
        ("Beacon indicators\n(rollout information)", "beacon"),
    ]
    short_labels = {
        "acrobat_product_visits": "Product visits", "acrobat_product_orders": "Product orders",
        "snapshot_promo_availability_window_count": "Available windows",
        "snapshot_active_status_promo_window_count": "Active windows",
        "quarter_Q2": "Q2", "quarter_Q3": "Q3", "quarter_Q4": "Q4",
        "fiscal_year_2024": "2024", "fiscal_year_2025": "2025", "fiscal_year_2026": "2026",
        "is_treated_country": "Status (rollout group)", "post_treatment": "Timing (post-rollout)",
    }
    # Keep the original bar order and colors; change only the focal method's label.
    bar_methods = ["pooled_ols", "pooled_lasso", "mixed_effects", "coco_cmaes", "anchor_regression"]
    colors = ["#44566B", "#087F72", "#D26A49", "#B48416", "#4576A5"]
    labels = dict(zip(METHODS, LABELS))
    features = frame.term.drop_duplicates().tolist()
    assert len(features) == 27 and len(frame) == 135
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.6), facecolor="white")
    fig.subplots_adjust(left=.085, right=.992, bottom=.17, top=.80, hspace=.63)
    plotted = []
    for ax, panel_groups in zip(axes, [groups[:3], groups[3:]]):
        positions, x = {}, 0.
        for index, (label, prefix) in enumerate(panel_groups):
            terms = [term for term in features if
                     (term in ["is_treated_country", "post_treatment"] if prefix == "beacon"
                      else term.startswith(prefix))]
            left, right = x - .49, x + len(terms) - .51
            for term in terms:
                positions[term] = x
                x += 1
            x += .7
            if index % 2 == 0:
                ax.axvspan(left, right, color="#F2F2F2", alpha=.65, zorder=0)
            ax.plot([left, right], [1.012, 1.012], transform=ax.get_xaxis_transform(),
                    color="#B6C7BE", lw=1, clip_on=False)
            ax.text((left + right) / 2, 1.035, label, transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=8.6, linespacing=1.2)
        terms = list(positions)
        plotted.extend(terms)
        for i, (method, color) in enumerate(zip(bar_methods, colors)):
            values = frame.loc[frame.method.eq(method)].set_index("term").loc[terms, "standardized_coefficient"].to_numpy()
            centers = np.array(list(positions.values())) + (i - 2) * .155
            bars = ax.bar(centers, values, width=.155 * .93, color=color, edgecolor="white", linewidth=.25, zorder=3)
            np.testing.assert_allclose([bar.get_height() for bar in bars], values)
        ticks = []
        for term in positions:
            if "_lag" in term:
                lag = int(term.rsplit("lag", 1)[1])
                ticks.append("$t$" if lag == 0 else f"$t-{lag}$")
            else:
                ticks.append(short_labels[term])
        ax.axhline(0, color="#27343A", lw=.8, zorder=2)
        ax.set(ylim=limits, xlim=(-.65, max(positions.values()) + .65),
               yticks=np.arange(limits[0], limits[1] + .001, .2))
        ax.set_xticks(list(positions.values()), ticks, rotation=45, ha="right", rotation_mode="anchor")
        ax.tick_params(axis="x", length=0, labelsize=9, pad=3)
        ax.tick_params(axis="y", length=0, labelsize=9)
        ax.grid(axis="y", color="#DDDDDD", lw=.45)
        ax.set_axisbelow(True)
        for side in ["left", "bottom"]:
            ax.spines[side].set_color("#555555")
            ax.spines[side].set_linewidth(.55)
    assert plotted == features
    fig.supylabel("Standardized coefficient", fontsize=10, x=.015)
    handles = [Patch(facecolor=color, label=labels[method]) for method, color in zip(bar_methods, colors)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.53, .99), ncol=3,
               frameon=False, fontsize=10, columnspacing=1.6, handlelength=1.5, handletextpad=.5)
    fig.savefig(output / "coefficient_bars_status_post_paper.png", bbox_inches="tight", pad_inches=.06)
    plt.close(fig)


def main():
    frame = load_comparison()
    output = RESULTS_DIR / "beacon_predictors/coefficient_bars_seed1234"
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "coefficient_comparison.csv", index=False)
    lower = np.floor(frame.standardized_coefficient.min() / .1) * .1
    upper = np.ceil((frame.standardized_coefficient.max() + .04) / .1) * .1
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 11,
                         "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False})
    plot_coefficients(frame, (lower, upper), output)
    ours = frame.loc[frame.method.eq("coco_cmaes")].set_index("term")
    top = ours.loc[ours.standardized_coefficient.abs().nlargest(5).index]
    top.to_csv(output / "top_five_coefficients.csv")
    lines = ["# Candidate Stable Predictive Associations", "",
             "These training-fit coefficients are forecasting hypotheses, not causal effects.",
             "Ranking magnitudes does not certify stability or statistical significance.", "",
             "| Predictor | Standardized coefficient |", "|---|---:|"]
    lines += [f"| {row.description} | {row.standardized_coefficient:+.4f} |" for row in top.itertuples()]
    lines += ["", "A standardized coefficient uses the training predictor and outcome standard deviations.",
              "Correlated lags can redistribute weights; they do not identify an exact response delay."]
    (output / "coefficient_interpretation.md").write_text("\n".join(lines) + "\n")
    write_json(output / "plot_validation.json", {"saved_predictions_reconstructed": True,
                                               "plotted_coefficients": len(frame)})
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
