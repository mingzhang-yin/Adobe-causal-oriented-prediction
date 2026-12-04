#!/usr/bin/env python3

from __future__ import annotations

import numpy as np
import pandas as pd

from common import (
    build_common_parser,
    coefficient_rows,
    compute_metrics,
    fit_standardizer,
    get_feature_columns,
    get_xy,
    inner_country_folds,
    load_option_a_panel,
    model_frame_columns,
    outer_country_folds,
    parse_float_grid,
    raw_coefficients_from_standardized,
    resolve_output_dir,
    save_run_artifacts,
    transform_features,
)


METHOD_NAME = "anchor_regression"
DEFAULT_GAMMA_GRID = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]


def fit_anchor_regression(X_train, y_train, groups, *, gamma: float, ridge_eps: float) -> tuple[float, np.ndarray]:
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float)
    x_center = X_train.mean(axis=0)
    y_center = float(np.mean(y_train))
    Xc = X_train - x_center
    yc = y_train - y_center

    anchors = pd.get_dummies(pd.Series(groups, dtype="string"), drop_first=False, dtype=float).to_numpy()
    anchors = anchors - anchors.mean(axis=0, keepdims=True)

    if anchors.size == 0 or np.allclose(anchors, 0.0):
        px = np.zeros_like(Xc)
        py = np.zeros_like(yc)
    else:
        ata_pinv = np.linalg.pinv(anchors.T @ anchors)
        px = anchors @ (ata_pinv @ (anchors.T @ Xc))
        py = anchors @ (ata_pinv @ (anchors.T @ yc))

    lhs = Xc.T @ Xc + (gamma - 1.0) * (Xc.T @ px) + ridge_eps * np.eye(Xc.shape[1])
    rhs = Xc.T @ yc + (gamma - 1.0) * (Xc.T @ py)
    coef = np.linalg.solve(lhs, rhs)
    intercept = y_center - float(x_center @ coef)
    return intercept, coef


def tune_gamma(
    train_df,
    feature_cols,
    target: str,
    gamma_grid: list[float],
    *,
    ridge_eps: float,
) -> tuple[float, list[dict[str, float]]]:
    if len(gamma_grid) == 1:
        return gamma_grid[0], [{"gamma": float(gamma_grid[0]), "mean_rmse": float("nan")}]

    best_gamma = gamma_grid[0]
    best_rmse = float("inf")
    score_rows: list[dict[str, float]] = []

    for gamma in gamma_grid:
        y_true_parts = []
        y_pred_parts = []
        for _, inner_train_df, inner_val_df in inner_country_folds(train_df):
            X_inner_train_raw, y_inner_train = get_xy(inner_train_df, feature_cols, target)
            X_inner_val_raw, y_inner_val = get_xy(inner_val_df, feature_cols, target)
            bundle = fit_standardizer(X_inner_train_raw, y_inner_train, standardize_y=False)
            X_inner_train = transform_features(X_inner_train_raw, bundle)
            X_inner_val = transform_features(X_inner_val_raw, bundle)
            intercept, coef = fit_anchor_regression(
                X_inner_train,
                y_inner_train,
                inner_train_df["country"].astype(str).to_numpy(),
                gamma=gamma,
                ridge_eps=ridge_eps,
            )
            y_pred_parts.append(intercept + X_inner_val @ coef)
            y_true_parts.append(y_inner_val)

        rmse = compute_metrics(np.concatenate(y_true_parts), np.concatenate(y_pred_parts))["rmse"]
        score_rows.append({"gamma": float(gamma), "mean_rmse": float(rmse)})
        if rmse < best_rmse - 1e-12 or (abs(rmse - best_rmse) <= 1e-12 and gamma < best_gamma):
            best_gamma = gamma
            best_rmse = rmse

    return best_gamma, score_rows


def main() -> None:
    parser = build_common_parser("Anchor regression baseline with inner leave-one-country-out tuning.")
    parser.add_argument("--gamma-grid", nargs="*", default=None)
    parser.add_argument("--ridge-eps", type=float, default=1e-8)
    args = parser.parse_args()

    gamma_grid = parse_float_grid(args.gamma_grid, DEFAULT_GAMMA_GRID)
    df = load_option_a_panel(args.sample)
    feature_cols = get_feature_columns()
    output_dir = resolve_output_dir(METHOD_NAME, args.sample, args.target, args.output_dir)

    fold_metrics: list[dict[str, object]] = []
    predictions: list[dict[str, object]] = []
    fold_coefs: list[dict[str, object]] = []
    tuning_rows: list[dict[str, object]] = []

    for fold_id, held_out_country, train_df, test_df in outer_country_folds(df, args.max_folds):
        best_gamma, score_rows = tune_gamma(
            train_df,
            feature_cols,
            args.target,
            gamma_grid,
            ridge_eps=args.ridge_eps,
        )
        for score_row in score_rows:
            tuning_rows.append({"fold_id": fold_id, "held_out_country": held_out_country, **score_row})

        X_train_raw, y_train = get_xy(train_df, feature_cols, args.target)
        X_test_raw, y_test = get_xy(test_df, feature_cols, args.target)
        bundle = fit_standardizer(X_train_raw, y_train, standardize_y=False)
        X_train = transform_features(X_train_raw, bundle)
        X_test = transform_features(X_test_raw, bundle)

        intercept_scaled, coef_scaled = fit_anchor_regression(
            X_train,
            y_train,
            train_df["country"].astype(str).to_numpy(),
            gamma=best_gamma,
            ridge_eps=args.ridge_eps,
        )
        y_pred = intercept_scaled + X_test @ coef_scaled
        raw_intercept, raw_coef = raw_coefficients_from_standardized(coef_scaled, intercept_scaled, bundle)

        metrics = compute_metrics(y_test, y_pred)
        fold_metrics.append(
            {
                "fold_id": fold_id,
                "held_out_country": held_out_country,
                "selected_gamma": float(best_gamma),
                "n_train": int(len(train_df)),
                "n_test": int(len(test_df)),
                **metrics,
            }
        )

        id_cols = model_frame_columns(test_df)
        for offset, row in enumerate(test_df[id_cols + [args.target]].itertuples(index=False)):
            row_dict = row._asdict()
            y_true = float(row_dict.pop(args.target))
            predictions.append(
                {
                    "fold_id": fold_id,
                    "held_out_country": held_out_country,
                    **row_dict,
                    "y_true": y_true,
                    "y_pred": float(y_pred[offset]),
                }
            )

        fold_coefs.extend(
            coefficient_rows(
                "outer_fold",
                feature_cols,
                raw_intercept,
                raw_coef,
                extra={"fold_id": fold_id, "held_out_country": held_out_country, "selected_gamma": float(best_gamma)},
            )
        )

    full_gamma, full_score_rows = tune_gamma(df, feature_cols, args.target, gamma_grid, ridge_eps=args.ridge_eps)
    X_full_raw, y_full = get_xy(df, feature_cols, args.target)
    full_bundle = fit_standardizer(X_full_raw, y_full, standardize_y=False)
    X_full = transform_features(X_full_raw, full_bundle)
    full_intercept_scaled, full_coef_scaled = fit_anchor_regression(
        X_full,
        y_full,
        df["country"].astype(str).to_numpy(),
        gamma=full_gamma,
        ridge_eps=args.ridge_eps,
    )
    full_intercept, full_coef = raw_coefficients_from_standardized(full_coef_scaled, full_intercept_scaled, full_bundle)
    full_sample_coefficients = coefficient_rows(
        "full_sample",
        feature_cols,
        full_intercept,
        full_coef,
        extra={"selected_gamma": float(full_gamma)},
    )

    config = {
        "method": METHOD_NAME,
        "sample": args.sample,
        "target": args.target,
        "feature_count": len(feature_cols),
        "gamma_grid": gamma_grid,
        "ridge_eps": args.ridge_eps,
        "seed": args.seed,
        "max_folds": args.max_folds,
    }
    summary = {
        "method": METHOD_NAME,
        "n_outer_folds": len(fold_metrics),
        "selected_gamma_full_sample": float(full_gamma),
        "full_sample_tuning": full_score_rows,
        "outer_tuning": tuning_rows,
    }
    save_run_artifacts(output_dir, config, fold_metrics, predictions, fold_coefs, full_sample_coefficients, summary)

    overall_rmse = sum(item["rmse"] for item in fold_metrics) / max(len(fold_metrics), 1)
    print(f"Saved {METHOD_NAME} results to {output_dir}")
    print(f"  outer folds: {len(fold_metrics)}")
    print(f"  mean fold RMSE: {overall_rmse:.6f}")


if __name__ == "__main__":
    main()
