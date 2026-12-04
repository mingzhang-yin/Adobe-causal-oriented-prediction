#!/usr/bin/env python3
"""Create independent toy data and optionally exercise all five fitting methods.

No Adobe records, fitted coefficients, or empirical summaries are used here.
The toy outcome is generated directly, not reconstructed from subscription logs.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from common import DATA_DIR, OPTION_A_COUNTRIES, RESULTS_DIR, TARGET_CHOICES


def synthetic_panel(seed=1729):
    rng = np.random.default_rng(seed)
    weeks = np.arange(151)
    year = 2023 + (weeks + 30) // 52
    week = (weeks + 30) % 52 + 1
    quarter = (week - 1) // 13 + 1
    parts = []
    for number, country in enumerate(OPTION_A_COUNTRIES):
        treated = number < 4
        start = 115 + number
        dates = np.array([f"{y}-{w:02d}" for y, w in zip(year, week)])
        frame = pd.DataFrame({
            "country": country, "environment": country, "week_index": weeks,
            "fiscal_week": dates, "fiscal_year": year,
            "fiscal_quarter": [f"{y}-Q{q}" for y, q in zip(year, quarter)],
            "quarter_of_year": [f"Q{q}" for q in quarter],
            "is_treated_country": treated, "post_treatment": treated & (weeks >= start),
            "role_group": "treated" if treated else "control",
            "role": "BEACON_TREATED" if treated else "CONTROL",
            "treatment_start": dates[start] if treated else pd.NA,
        })
        frame["row_id"] = country + "__" + frame.fiscal_week
        for base in ("brand_media_hybrid_spend", "dp_spend_funnel", "dconv_spend_funnel"):
            series = rng.lognormal(mean=2 + number / 20, sigma=.4, size=len(weeks) + 4)
            if base == "brand_media_hybrid_spend" and not treated:
                series[:] = 0
            for lag in range(5):
                frame[f"{base}_lag{lag}"] = series[4 - lag:len(series) - lag]
        frame["acrobat_product_visits"] = rng.lognormal(4, .3, len(weeks))
        frame["acrobat_product_orders"] = rng.lognormal(3, .3, len(weeks))
        promotion = rng.integers(0, 4, len(weeks))
        frame["snapshot_promo_availability_window_count"] = promotion
        frame["snapshot_active_status_promo_window_count"] = promotion
        for q in (2, 3, 4):
            frame[f"quarter_Q{q}"] = (quarter == q).astype(int)
        for y in (2024, 2025, 2026):
            frame[f"fiscal_year_{y}"] = (year == y).astype(int)
        outcome = (40 + .7 * frame.acrobat_product_orders + .4 * frame.dconv_spend_funnel_lag0
                   + .2 * frame.dp_spend_funnel_lag0 + .1 * frame.brand_media_hybrid_spend_lag0
                   + (number - 5) * .15 * frame.acrobat_product_visits
                   + rng.normal(0, 2, len(weeks)))
        frame[TARGET_CHOICES[0]] = outcome
        frame[TARGET_CHOICES[1]] = outcome + rng.normal(5, .5, len(weeks))
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", action="store_true", help="Also fit all five methods on one toy country holdout")
    args = parser.parse_args()
    path = DATA_DIR / "panel_option_a_l4_main.csv"
    if path.exists():
        parser.error("Refusing to overwrite an existing panel; choose an empty ADOBE_DATA_DIR.")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    panel = synthetic_panel()
    panel.to_csv(path, index=False)
    print(f"Synthetic data only: {path}")
    if args.fit:
        from benchmark_predictive_robustness import FEATURES, METHODS, TARGET, country_partitions
        from benchmark_environment_splits import evaluate_one

        split = country_partitions(panel, 1235)["group_1"]
        train = panel.loc[panel.country.isin(split["train"])]
        test = panel.loc[panel.country.isin(split["test"])]
        rows = []
        for method in METHODS:
            _, _, metrics, _, _ = evaluate_one(method, "synthetic", train, test, FEATURES, TARGET, 1234)
            rows.append(metrics)
            print(f"Synthetic smoke test passed: {method}", flush=True)
        output = RESULTS_DIR / "synthetic_demo"
        output.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(output / "metrics.csv", index=False)


if __name__ == "__main__":
    main()
