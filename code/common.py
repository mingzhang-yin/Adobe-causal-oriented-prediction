#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("ADOBE_DATA_DIR", ROOT / "data")).expanduser().resolve()
RAW_DIR = Path(os.environ.get("ADOBE_RAW_DIR", ROOT / "private_inputs")).expanduser().resolve()
RESULTS_DIR = Path(os.environ.get("ADOBE_RESULTS_DIR", ROOT / "results")).expanduser().resolve()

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

TARGET_CHOICES = [
    "future_13w_twp_geomean",
    "future_13w_conversions_geomean",
]

SAMPLE_TO_FILE = {
    "main": DATA_DIR / "panel_option_a_l4_main.csv",
    "strict": DATA_DIR / "panel_option_a_l4_strict.csv",
}


def read_feature_file(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


KNOWN_EXOGENOUS_COLUMNS = [f"quarter_Q{q}" for q in (2, 3, 4)] + [
    f"fiscal_year_{year}" for year in (2024, 2025, 2026)]
PRIMARY_FEATURE_COLUMNS = [f"{base}_lag{lag}"
                           for base in ("brand_media_hybrid_spend", "dp_spend_funnel", "dconv_spend_funnel")
                           for lag in range(5)] + [
    "acrobat_product_visits", "acrobat_product_orders",
    "snapshot_promo_availability_window_count", "snapshot_active_status_promo_window_count",
] + KNOWN_EXOGENOUS_COLUMNS


def source_key(path: Path) -> str:
    """Portable provenance keys without exposing machine-specific directories."""
    path = Path(path).resolve()
    for prefix, root in [("data", DATA_DIR), ("raw", RAW_DIR), ("results", RESULTS_DIR), ("repo", ROOT)]:
        if path.is_relative_to(root):
            return prefix + "/" + str(path.relative_to(root))
    raise ValueError(f"Source lies outside configured project directories: {path.name}")


def resolve_source(key: str) -> Path:
    prefix, relative = key.split("/", 1)
    root = {"data": DATA_DIR, "raw": RAW_DIR, "results": RESULTS_DIR, "repo": ROOT}[prefix]
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Invalid source key")
    return path


def describe_feature(name: str) -> str:
    definitions = {
        "brand_media_hybrid_spend": "Brand/creation spending",
        "dp_spend_funnel": "Demand Progression spending",
        "dconv_spend_funnel": "Demand Conversion spending",
        "acrobat_product_visits": "Current product visits",
        "acrobat_product_orders": "Current product orders",
        "snapshot_promo_availability_window_count": "Available promotion windows (retrospective snapshot)",
        "snapshot_active_status_promo_window_count": "Active promotion windows (retrospective snapshot)",
        "is_treated_country": "Beacon rollout-group membership",
        "post_treatment": "At or after the official rollout (zero for comparison countries)",
    }
    if "_lag" in name:
        base, lag = name.rsplit("_lag", 1)
        return definitions[base] + (" in the current week" if lag == "0" else f" {lag} weeks earlier")
    if name.startswith("quarter_"):
        return f"Fiscal quarter {name.split('_')[-1]} relative to Q1"
    if name.startswith("fiscal_year_"):
        return f"Fiscal year {name.split('_')[-1]} relative to 2023"
    return definitions[name]


@dataclass
class StandardizationBundle:
    x_mean: np.ndarray
    x_scale: np.ndarray
    y_mean: float
    y_scale: float
    standardize_y: bool


def build_common_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--sample", choices=sorted(SAMPLE_TO_FILE), default="main")
    parser.add_argument("--target", choices=TARGET_CHOICES, default="future_13w_twp_geomean")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-folds", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1234)
    return parser


def load_option_a_panel(sample: str) -> pd.DataFrame:
    if sample not in SAMPLE_TO_FILE:
        raise ValueError(f"Unknown sample: {sample}")
    if not SAMPLE_TO_FILE[sample].exists():
        raise FileNotFoundError(
            "Prepared data are not distributed. Set ADOBE_DATA_DIR to an authorized "
            "local data directory, or run code/synthetic_demo.py first."
        )

    df = pd.read_csv(
        SAMPLE_TO_FILE[sample],
        dtype={
            "row_id": "string",
            "environment": "string",
            "country": "string",
            "role": "string",
            "role_group": "string",
            "fiscal_week": "string",
            "fiscal_quarter": "string",
            "quarter_of_year": "string",
            "treatment_start": "string",
        },
    )
    df["country"] = pd.Categorical(df["country"], categories=OPTION_A_COUNTRIES, ordered=True)
    return df.sort_values(["country", "week_index"]).reset_index(drop=True)


def get_feature_columns() -> list[str]:
    return list(PRIMARY_FEATURE_COLUMNS)


def get_known_exogenous_columns() -> list[str]:
    return list(KNOWN_EXOGENOUS_COLUMNS)


def get_known_exogenous_indices(feature_cols: Sequence[str]) -> list[int]:
    known_set = set(KNOWN_EXOGENOUS_COLUMNS)
    return [idx for idx, name in enumerate(feature_cols) if name in known_set]


def country_order(df: pd.DataFrame) -> list[str]:
    present = set(df["country"].astype(str))
    return [country for country in OPTION_A_COUNTRIES if country in present]


def outer_country_folds(df: pd.DataFrame, max_folds: int | None = None) -> Iterator[tuple[int, str, pd.DataFrame, pd.DataFrame]]:
    countries = country_order(df)
    if max_folds is not None:
        countries = countries[:max_folds]

    for fold_id, held_out_country in enumerate(countries, start=1):
        test_mask = df["country"].astype(str) == held_out_country
        train_df = df.loc[~test_mask].copy()
        test_df = df.loc[test_mask].copy()
        yield fold_id, held_out_country, train_df, test_df


def inner_country_folds(df: pd.DataFrame) -> Iterator[tuple[str, pd.DataFrame, pd.DataFrame]]:
    for held_out_country in country_order(df):
        val_mask = df["country"].astype(str) == held_out_country
        inner_train = df.loc[~val_mask].copy()
        inner_val = df.loc[val_mask].copy()
        yield held_out_country, inner_train, inner_val


def get_xy(df: pd.DataFrame, feature_cols: Sequence[str], target: str) -> tuple[np.ndarray, np.ndarray]:
    X = df.loc[:, list(feature_cols)].to_numpy(dtype=float)
    y = df.loc[:, target].to_numpy(dtype=float)
    return X, y


def fit_standardizer(X_train: np.ndarray, y_train: np.ndarray, *, standardize_y: bool) -> StandardizationBundle:
    x_mean = np.asarray(X_train.mean(axis=0), dtype=float)
    x_scale = np.asarray(X_train.std(axis=0, ddof=0), dtype=float)
    x_scale = np.where(np.abs(x_scale) < 1e-12, 1.0, x_scale)

    if standardize_y:
        y_mean = float(np.mean(y_train))
        y_scale = float(np.std(y_train, ddof=0))
        if abs(y_scale) < 1e-12:
            y_scale = 1.0
    else:
        y_mean = 0.0
        y_scale = 1.0

    return StandardizationBundle(
        x_mean=x_mean,
        x_scale=x_scale,
        y_mean=y_mean,
        y_scale=y_scale,
        standardize_y=standardize_y,
    )


def transform_features(X: np.ndarray, bundle: StandardizationBundle) -> np.ndarray:
    return (np.asarray(X, dtype=float) - bundle.x_mean) / bundle.x_scale


def transform_target(y: np.ndarray, bundle: StandardizationBundle) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if bundle.standardize_y:
        return (y - bundle.y_mean) / bundle.y_scale
    return y.copy()


def inverse_target(y_scaled: np.ndarray, bundle: StandardizationBundle) -> np.ndarray:
    y_scaled = np.asarray(y_scaled, dtype=float)
    if bundle.standardize_y:
        return bundle.y_mean + bundle.y_scale * y_scaled
    return y_scaled.copy()


def raw_coefficients_from_standardized(
    coef_scaled: np.ndarray,
    intercept_scaled: float,
    bundle: StandardizationBundle,
) -> tuple[float, np.ndarray]:
    coef_scaled = np.asarray(coef_scaled, dtype=float)
    raw_coef = bundle.y_scale * coef_scaled / bundle.x_scale
    raw_intercept = bundle.y_mean + bundle.y_scale * float(intercept_scaled) - float(bundle.x_mean @ raw_coef)
    return raw_intercept, raw_coef


def solve_ols_with_intercept(X: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    X_aug = np.column_stack([np.ones(X.shape[0]), X])
    beta, _, _, _ = np.linalg.lstsq(X_aug, y, rcond=None)
    return float(beta[0]), np.asarray(beta[1:], dtype=float)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    resid = y_true - y_pred
    rmse = math.sqrt(float(np.mean(resid ** 2)))
    mae = float(np.mean(np.abs(resid)))
    rss = float(np.sum(resid ** 2))
    centered = y_true - float(np.mean(y_true))
    tss = float(np.sum(centered ** 2))
    r2 = float("nan") if tss <= 0 else 1.0 - rss / tss
    return {
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
    }


def resolve_output_dir(method_name: str, sample: str, target: str, output_dir: Path | None) -> Path:
    if output_dir is not None:
        return output_dir
    return RESULTS_DIR / method_name / f"{sample}__{target}"


def parse_float_grid(items: Sequence[str] | None, default: Sequence[float]) -> list[float]:
    if not items:
        return list(default)

    values: list[float] = []
    for item in items:
        for part in str(item).split(","):
            stripped = part.strip()
            if stripped:
                values.append(float(stripped))
    return values


def coefficient_rows(
    fit_label: str,
    feature_cols: Sequence[str],
    intercept: float,
    coef: np.ndarray,
    extra: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    base_extra = {} if extra is None else dict(extra)
    rows.append({**base_extra, "fit_label": fit_label, "term": "intercept", "coefficient": float(intercept)})
    for feature_name, value in zip(feature_cols, np.asarray(coef, dtype=float)):
        rows.append({**base_extra, "fit_label": fit_label, "term": feature_name, "coefficient": float(value)})
    return rows


def overall_metrics_from_predictions(predictions_df: pd.DataFrame) -> dict[str, Any]:
    metrics = compute_metrics(predictions_df["y_true"].to_numpy(), predictions_df["y_pred"].to_numpy())
    metrics["n_obs"] = int(len(predictions_df))
    metrics["n_countries"] = int(predictions_df["held_out_country"].nunique())
    return metrics


def write_json(path: Path, payload: dict[str, Any]) -> None:
    def _default(value: Any) -> Any:
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, (np.floating, np.integer)):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, pd.Series):
            return value.to_dict()
        raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")

    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=_default) + "\n", encoding="utf-8")


def save_run_artifacts(
    output_dir: Path,
    config: dict[str, Any],
    fold_metrics: Sequence[dict[str, Any]],
    predictions: Sequence[dict[str, Any]],
    fold_coefficients: Sequence[dict[str, Any]],
    full_sample_coefficients: Sequence[dict[str, Any]],
    summary: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "config.json", config)
    pd.DataFrame(fold_metrics).to_csv(output_dir / "fold_metrics.csv", index=False)
    pred_df = pd.DataFrame(predictions)
    pred_df.to_csv(output_dir / "predictions.csv", index=False)
    pd.DataFrame(fold_coefficients).to_csv(output_dir / "fold_coefficients.csv", index=False)
    pd.DataFrame(full_sample_coefficients).to_csv(output_dir / "full_sample_coefficients.csv", index=False)
    summary_payload = dict(summary)
    if not pred_df.empty:
        summary_payload.setdefault("overall_metrics", overall_metrics_from_predictions(pred_df))
    write_json(output_dir / "summary.json", summary_payload)


def model_frame_columns(df: pd.DataFrame) -> list[str]:
    cols = ["row_id", "country", "fiscal_week", "role_group", "is_treated_country"]
    return [col for col in cols if col in df.columns]
