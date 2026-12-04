#!/usr/bin/env python3

"""Shared train-only fitting backend for the five retained methods."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from anchor_regression import DEFAULT_GAMMA_GRID, fit_anchor_regression, tune_gamma
from coco_cmaes import fit_coco_on_dataframe as fit_coco_cmaes
from common import (
    OPTION_A_COUNTRIES,
    RESULTS_DIR,
    SAMPLE_TO_FILE,
    TARGET_CHOICES,
    coefficient_rows,
    compute_metrics,
    fit_standardizer,
    get_feature_columns,
    get_xy,
    inverse_target,
    load_option_a_panel,
    model_frame_columns,
    raw_coefficients_from_standardized,
    solve_ols_with_intercept,
    transform_features,
    transform_target,
    write_json,
)
from mixed_effects import fit_random_intercept_mixed_model
from pooled_lasso import DEFAULT_ALPHA_GRID, fit_lasso_model, tune_alpha


def fit_method(method: str, train_df: pd.DataFrame, feature_cols: list[str], target: str, seed: int):
    X_raw, y = get_xy(train_df, feature_cols, target)
    diagnostics = {}
    if method == "pooled_lasso":
        alpha, scores = tune_alpha(
            train_df, feature_cols, target, DEFAULT_ALPHA_GRID, max_iter=20000, seed=seed
        )
        bundle = fit_standardizer(X_raw, y, standardize_y=True)
        X = transform_features(X_raw, bundle)
        model = fit_lasso_model(X, transform_target(y, bundle), alpha, max_iter=20000, seed=seed)
        coef, intercept = model.coef_, float(model.intercept_)
        diagnostics = {"selected_alpha": alpha, "inner_country_scores": scores, "n_nonzero": int(np.count_nonzero(coef))}
    elif method == "coco_cmaes":
        args = SimpleNamespace(
            eq20_weight=0.0,
            no_known_exogenous=False,
            init="erm",
            cma_sigma0=0.02,
            cma_maxiter=500,
            cma_popsize=None,
        )
        bundle, result = fit_coco_cmaes(train_df, feature_cols, target, lambda_r=0.01, args=args, seed=seed)
        coef, intercept = result.alpha, 0.0
        diagnostics = {
            "lambda_r": 0.01,
            "objective": result.objective,
            "coco_term": result.coco_term,
            "risk_term": result.risk_term,
            "eq20_term": result.eq20_term,
            "iterations": result.iterations,
            "support_size": int(np.count_nonzero(np.abs(coef) > 1e-6)),
            "optimizer_diagnostics": result.diagnostics,
        }
    else:
        bundle = fit_standardizer(X_raw, y, standardize_y=False)
        X = transform_features(X_raw, bundle)
        if method == "pooled_ols":
            intercept, coef = solve_ols_with_intercept(X, y)
        elif method == "mixed_effects":
            result = fit_random_intercept_mixed_model(
                X, y, train_df["country"].astype(str).to_numpy(), max_iter=200, methods=["lbfgs", "powell"]
            )
            intercept, coef = result["intercept_scaled"], result["coef_scaled"]
            diagnostics = {key: value for key, value in result.items() if key not in {"intercept_scaled", "coef_scaled"}}
        elif method == "anchor_regression":
            gamma, scores = tune_gamma(train_df, feature_cols, target, DEFAULT_GAMMA_GRID, ridge_eps=1e-8)
            intercept, coef = fit_anchor_regression(
                X, y, train_df["country"].astype(str).to_numpy(), gamma=gamma, ridge_eps=1e-8
            )
            diagnostics = {"selected_gamma": gamma, "inner_country_scores": scores}
        else:
            raise ValueError(f"Unknown method: {method}")
    return bundle, float(intercept), np.asarray(coef, dtype=float), diagnostics


def evaluate_one(method, split, train_df, test_df, feature_cols, target, seed):
    bundle, intercept, coef, diagnostics = fit_method(method, train_df, feature_cols, target, seed)
    X_test_raw, y_true = get_xy(test_df, feature_cols, target)
    y_pred = inverse_target(intercept + transform_features(X_test_raw, bundle) @ coef, bundle)
    raw_intercept, raw_coef = raw_coefficients_from_standardized(coef, intercept, bundle)
    reconstructed = raw_intercept + X_test_raw @ raw_coef
    if not np.isfinite(y_pred).all() or not np.allclose(y_pred, reconstructed, rtol=1e-8, atol=1e-6):
        raise AssertionError(f"Non-finite or unreconstructable predictions: {split}/{method}")

    predictions = test_df[model_frame_columns(test_df)].copy()
    predictions.insert(0, "split", split)
    predictions.insert(1, "method", method)
    predictions["y_true"] = y_true
    predictions["y_pred"] = y_pred
    predictions["country"] = predictions["country"].astype(str)
    country_rows = []
    for country, part in predictions.groupby("country", sort=False):
        country_rows.append({
            "split": split,
            "method": method,
            "country": country,
            "n_test": len(part),
            **compute_metrics(part.y_true, part.y_pred),
        })
    country_metrics = pd.DataFrame(country_rows)
    metrics = {
        "split": split,
        "method": method,
        "n_train": len(train_df),
        "n_test": len(test_df),
        "n_train_countries": train_df.country.nunique(),
        "n_test_countries": test_df.country.nunique(),
        **compute_metrics(y_true, y_pred),
        "mean_country_rmse": country_metrics.rmse.mean(),
        "mean_country_mae": country_metrics.mae.mean(),
        "mean_country_r2": country_metrics.r2.mean(),
    }
    coefficients = pd.DataFrame(coefficient_rows(split, feature_cols, raw_intercept, raw_coef))
    coefficients.insert(0, "method", method)
    coefficients.insert(0, "split", split)
    return predictions, country_metrics, metrics, coefficients, diagnostics
