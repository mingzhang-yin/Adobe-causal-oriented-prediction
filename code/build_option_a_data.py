#!/usr/bin/env python3

from __future__ import annotations

import numpy as np
import pandas as pd
from common import DATA_DIR, RAW_DIR


INPUT_PANEL = RAW_DIR / "country_week_panel.csv"
OUTPUT_DIR = DATA_DIR

OPTION_A_COUNTRIES = [
    "US",
    "DE",
    "JP",
    "GB",
    "BR",
    "CA",
    "MX",
    "ES",
    "IT",
    "TR",
    "PL",
    "NL",
]

L = 4
PRIMARY_TREATMENT = "brand_media_hybrid_spend"
ALTERNATIVE_TREATMENTS = ["brand_media_spend", "dc_spend_funnel"]
LOWER_FUNNEL_SPEND = ["dp_spend_funnel", "dconv_spend_funnel"]
LAG_SERIES = [PRIMARY_TREATMENT] + ALTERNATIVE_TREATMENTS + LOWER_FUNNEL_SPEND
NON_LAGGED_CORE = [
    "acrobat_product_visits",
    "acrobat_product_orders",
    "snapshot_promo_availability_window_count",
    "snapshot_active_status_promo_window_count",
]
FORWARD_OUTCOMES = [
    "future_13w_twp_geomean",
    "future_13w_conversions_geomean",
]
CURRENT_OUTCOMES = [
    "twp_subs",
    "total_conversions",
    "total_sales_usd",
    "gross_new_arr_usd",
]

BASE_DESCRIPTIONS = {
    "brand_media_hybrid_spend": "Beacon spend proxy using brand-media channels union Demand Creation-labeled spend.",
    "brand_media_spend": "Brand-media channel spend using the stable channel definition only.",
    "dc_spend_funnel": "Demand Creation spend using Adobe's funnel label.",
    "dp_spend_funnel": "Demand Progression spend using Adobe's funnel label.",
    "dconv_spend_funnel": "Demand Conversion spend using Adobe's funnel label.",
    "acrobat_product_visits": "Acrobat product visits across the two reported surfaces.",
    "acrobat_product_orders": "Acrobat product telemetry orders across the two reported surfaces.",
    "snapshot_promo_availability_window_count": "Count of nominally available promo windows from the snapshot table.",
    "snapshot_active_status_promo_window_count": "Count of ACTIVE-status promo windows from the snapshot table.",
    "future_13w_twp_geomean": "Future 13-week geometric mean of trial-to-paid subscriptions.",
    "future_13w_conversions_geomean": "Future 13-week geometric mean of total new subscriptions.",
    "twp_subs": "Current-week trial-to-paid subscriptions.",
    "total_conversions": "Current-week total new subscriptions.",
    "total_sales_usd": "Current-week Gross New ARR in USD.",
    "gross_new_arr_usd": "Alias of current-week Gross New ARR in USD.",
}


def load_panel() -> pd.DataFrame:
    df = pd.read_csv(
        INPUT_PANEL,
        dtype={
            "country": "string",
            "fiscal_week": "string",
            "fiscal_quarter": "string",
            "role": "string",
            "treatment_start": "string",
        },
    )

    df = df[df["country"].isin(OPTION_A_COUNTRIES)].copy()
    df["country"] = pd.Categorical(df["country"], categories=OPTION_A_COUNTRIES, ordered=True)
    df = df.sort_values(["country", "week_index"]).reset_index(drop=True)

    bool_cols = [
        "taxonomy_break",
        "post_treatment",
        "ca_contamination_flag",
        "jp_pilot_flag",
        "outcome_partial_week_flag",
    ]
    for col in bool_cols:
        df[col] = df[col].fillna(False).astype(bool)

    df["environment"] = df["country"].astype(str)
    df["role_group"] = np.where(df["role"].eq("BEACON_TREATED"), "treated", "control")
    df["is_treated_country"] = df["role_group"].eq("treated")
    df["quarter_of_year"] = df["fiscal_quarter"].astype(str).str.extract(r"(Q[1-4])$", expand=False)
    df["quarter_of_year"] = pd.Categorical(
        df["quarter_of_year"],
        categories=["Q1", "Q2", "Q3", "Q4"],
        ordered=True,
    )
    df["row_id"] = df["country"].astype(str) + "__" + df["fiscal_week"].astype(str)
    return df


def add_calendar_dummies(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    quarter_dummies = pd.get_dummies(df["quarter_of_year"], prefix="quarter", dtype=int)
    quarter_dummies = quarter_dummies.drop(columns=["quarter_Q1"])

    year_dummies = pd.get_dummies(df["fiscal_year"].astype(int).astype(str), prefix="fiscal_year", dtype=int)
    year_dummies = year_dummies.drop(columns=["fiscal_year_2023"])

    quarter_cols = quarter_dummies.columns.tolist()
    year_cols = year_dummies.columns.tolist()
    df = pd.concat([df, quarter_dummies, year_dummies], axis=1)
    return df, quarter_cols, year_cols


def add_lags(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    lagged = {}
    for base_col in LAG_SERIES:
        cols = []
        for lag in range(L + 1):
            col = f"{base_col}_lag{lag}"
            df[col] = df.groupby("country", sort=False, observed=True)[base_col].shift(lag)
            cols.append(col)
        lagged[base_col] = cols
    return df, lagged


def build_feature_manifest(
    primary_feature_cols: list[str],
    lagged: dict[str, list[str]],
    quarter_cols: list[str],
    year_cols: list[str],
) -> pd.DataFrame:
    rows = []
    primary_set = set(primary_feature_cols)
    known_exogenous_set = set(quarter_cols + year_cols)

    group_lookup = {
        "brand_media_hybrid_spend": "primary_treatment_lag",
        "brand_media_spend": "alternative_treatment_lag",
        "dc_spend_funnel": "alternative_treatment_lag",
        "dp_spend_funnel": "lower_funnel_lag",
        "dconv_spend_funnel": "lower_funnel_lag",
        "acrobat_product_visits": "engagement",
        "acrobat_product_orders": "engagement",
        "snapshot_promo_availability_window_count": "promo_context",
        "snapshot_active_status_promo_window_count": "promo_context",
    }

    for base_col in LAG_SERIES:
        for lag, feature_name in enumerate(lagged[base_col]):
            rows.append(
                {
                    "feature_name": feature_name,
                    "feature_group": group_lookup[base_col],
                    "source_column": base_col,
                    "lag": lag,
                    "included_in_primary_x": feature_name in primary_set,
                    "known_exogenous_for_coco": False,
                    "description": f"Week t-{lag} of {BASE_DESCRIPTIONS[base_col]}",
                    "reference_level": "",
                }
            )

    for feature_name in NON_LAGGED_CORE:
        rows.append(
            {
                "feature_name": feature_name,
                "feature_group": group_lookup[feature_name],
                "source_column": feature_name,
                "lag": "",
                "included_in_primary_x": feature_name in primary_set,
                "known_exogenous_for_coco": False,
                "description": BASE_DESCRIPTIONS[feature_name],
                "reference_level": "",
            }
        )

    quarter_descriptions = {
        "quarter_Q2": "Fiscal-quarter dummy for Q2; Q1 is the omitted reference level.",
        "quarter_Q3": "Fiscal-quarter dummy for Q3; Q1 is the omitted reference level.",
        "quarter_Q4": "Fiscal-quarter dummy for Q4; Q1 is the omitted reference level.",
    }
    year_descriptions = {
        "fiscal_year_2024": "Fiscal-year dummy for 2024; 2023 is the omitted reference level.",
        "fiscal_year_2025": "Fiscal-year dummy for 2025; 2023 is the omitted reference level.",
        "fiscal_year_2026": "Fiscal-year dummy for 2026; 2023 is the omitted reference level.",
    }

    for feature_name in quarter_cols:
        rows.append(
            {
                "feature_name": feature_name,
                "feature_group": "calendar",
                "source_column": "quarter_of_year",
                "lag": "",
                "included_in_primary_x": feature_name in primary_set,
                "known_exogenous_for_coco": True,
                "description": quarter_descriptions[feature_name],
                "reference_level": "Q1",
            }
        )

    for feature_name in year_cols:
        rows.append(
            {
                "feature_name": feature_name,
                "feature_group": "calendar",
                "source_column": "fiscal_year",
                "lag": "",
                "included_in_primary_x": feature_name in primary_set,
                "known_exogenous_for_coco": True,
                "description": year_descriptions[feature_name],
                "reference_level": "2023",
            }
        )

    return pd.DataFrame(rows)


def build_environment_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby(["country", "role_group"], observed=True)
        .agg(
            treatment_start=(
                "treatment_start",
                lambda s: s.dropna().iloc[0] if s.dropna().shape[0] else "",
            ),
            n_raw_panel=("row_id", "size"),
            n_forward_target=("sample_all_forward_outcomes_available", "sum"),
            n_l4_main=("sample_option_a_l4_main", "sum"),
            n_l4_no_ca_contamination=("sample_option_a_l4_no_ca_contamination", "sum"),
            n_l4_no_jp_pilot=("sample_option_a_l4_no_jp_pilot", "sum"),
            n_l4_strict=("sample_option_a_l4_strict", "sum"),
            ca_contamination_rows_in_l4_main=("ca_contamination_in_main_sample", "sum"),
            jp_pilot_rows_in_l4_main=("jp_pilot_in_main_sample", "sum"),
        )
        .reset_index()
    )

    first_last_main = (
        df[df["sample_option_a_l4_main"]]
        .groupby("country", observed=True)
        .agg(first_week_l4_main=("fiscal_week", "min"), last_week_l4_main=("fiscal_week", "max"))
        .reset_index()
    )

    first_last_strict = (
        df[df["sample_option_a_l4_strict"]]
        .groupby("country", observed=True)
        .agg(first_week_l4_strict=("fiscal_week", "min"), last_week_l4_strict=("fiscal_week", "max"))
        .reset_index()
    )

    summary = summary.merge(first_last_main, on="country", how="left")
    summary = summary.merge(first_last_strict, on="country", how="left")
    return summary.sort_values("country").reset_index(drop=True)


def build_fold_summary(env_summary: pd.DataFrame) -> pd.DataFrame:
    total_main = int(env_summary["n_l4_main"].sum())
    total_strict = int(env_summary["n_l4_strict"].sum())

    rows = []
    for fold_id, row in enumerate(env_summary.itertuples(index=False), start=1):
        rows.append(
            {
                "fold_id": fold_id,
                "held_out_country": row.country,
                "held_out_role_group": row.role_group,
                "n_test_main": int(row.n_l4_main),
                "n_train_main": total_main - int(row.n_l4_main),
                "n_test_strict": int(row.n_l4_strict),
                "n_train_strict": total_strict - int(row.n_l4_strict),
            }
        )
    return pd.DataFrame(rows)


def write_text_file(path, items: list[str]) -> None:
    path.write_text("\n".join(items) + "\n", encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_panel()
    df, quarter_cols, year_cols = add_calendar_dummies(df)
    df, lagged = add_lags(df)

    primary_feature_cols = (
        lagged[PRIMARY_TREATMENT]
        + lagged["dp_spend_funnel"]
        + lagged["dconv_spend_funnel"]
        + NON_LAGGED_CORE
        + quarter_cols
        + year_cols
    )
    known_exogenous_cols = quarter_cols + year_cols

    df["sample_primary_outcome_available"] = df[FORWARD_OUTCOMES[0]].notna()
    df["sample_secondary_outcome_available"] = df[FORWARD_OUTCOMES[1]].notna()
    df["sample_all_forward_outcomes_available"] = df[FORWARD_OUTCOMES].notna().all(axis=1)
    df["sample_l4_primary_x_available"] = df[primary_feature_cols].notna().all(axis=1)
    df["sample_option_a_l4_main"] = (
        df["sample_all_forward_outcomes_available"] & df["sample_l4_primary_x_available"]
    )
    df["sample_option_a_l4_no_ca_contamination"] = (
        df["sample_option_a_l4_main"] & ~df["ca_contamination_flag"]
    )
    df["sample_option_a_l4_no_jp_pilot"] = df["sample_option_a_l4_main"] & ~df["jp_pilot_flag"]
    df["sample_option_a_l4_strict"] = (
        df["sample_option_a_l4_main"] & ~df["ca_contamination_flag"] & ~df["jp_pilot_flag"]
    )
    df["ca_contamination_in_main_sample"] = (
        df["sample_option_a_l4_main"] & df["ca_contamination_flag"]
    )
    df["jp_pilot_in_main_sample"] = df["sample_option_a_l4_main"] & df["jp_pilot_flag"]

    id_and_design_cols = [
        "row_id",
        "environment",
        "country",
        "role",
        "role_group",
        "is_treated_country",
        "fiscal_week",
        "week_index",
        "fiscal_quarter",
        "quarter_of_year",
        "fiscal_year",
        "treatment_start",
        "post_treatment",
        "weeks_since_treatment_start",
        "taxonomy_break",
        "ca_contamination_flag",
        "jp_pilot_flag",
        "outcome_partial_week_flag",
    ]
    raw_series_cols = [
        PRIMARY_TREATMENT,
        "brand_media_spend",
        "dc_spend_funnel",
        "dp_spend_funnel",
        "dconv_spend_funnel",
        "acrobat_product_visits",
        "acrobat_product_orders",
        "snapshot_promo_availability_window_count",
        "snapshot_active_status_promo_window_count",
    ]
    lag_cols = [col for base_col in LAG_SERIES for col in lagged[base_col]]
    sample_flag_cols = [
        "sample_primary_outcome_available",
        "sample_secondary_outcome_available",
        "sample_all_forward_outcomes_available",
        "sample_l4_primary_x_available",
        "sample_option_a_l4_main",
        "sample_option_a_l4_no_ca_contamination",
        "sample_option_a_l4_no_jp_pilot",
        "sample_option_a_l4_strict",
    ]

    ordered_cols = (
        id_and_design_cols
        + FORWARD_OUTCOMES
        + CURRENT_OUTCOMES
        + raw_series_cols
        + lag_cols
        + quarter_cols
        + year_cols
        + sample_flag_cols
    )

    full_panel = df[ordered_cols].copy()
    main_panel = full_panel[full_panel["sample_option_a_l4_main"]].copy()
    strict_panel = full_panel[full_panel["sample_option_a_l4_strict"]].copy()

    feature_manifest = build_feature_manifest(primary_feature_cols, lagged, quarter_cols, year_cols)
    env_summary = build_environment_summary(df)
    folds = build_fold_summary(env_summary)

    full_panel.to_csv(OUTPUT_DIR / "panel_option_a_full.csv", index=False)
    main_panel.to_csv(OUTPUT_DIR / "panel_option_a_l4_main.csv", index=False)
    strict_panel.to_csv(OUTPUT_DIR / "panel_option_a_l4_strict.csv", index=False)
    feature_manifest.to_csv(OUTPUT_DIR / "feature_manifest.csv", index=False)
    env_summary.to_csv(OUTPUT_DIR / "environment_summary.csv", index=False)
    folds.to_csv(OUTPUT_DIR / "leave_one_country_out_folds.csv", index=False)
    write_text_file(OUTPUT_DIR / "primary_feature_columns.txt", primary_feature_cols)
    write_text_file(OUTPUT_DIR / "known_exogenous_columns.txt", known_exogenous_cols)

    print("Wrote Option A data package to", OUTPUT_DIR)
    print("  full panel rows:", len(full_panel))
    print("  main L=4 rows:", len(main_panel))
    print("  strict L=4 rows:", len(strict_panel))
    print("  primary feature dimension:", len(primary_feature_cols))


if __name__ == "__main__":
    main()
