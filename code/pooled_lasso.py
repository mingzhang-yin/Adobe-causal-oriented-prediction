#!/usr/bin/env python3

from __future__ import annotations

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso

from common import (
    build_common_parser,
    coefficient_rows,
    compute_metrics,
    fit_standardizer,
    get_feature_columns,
    get_xy,
    inner_country_folds,
    inverse_target,
    load_option_a_panel,
    model_frame_columns,
    outer_country_folds,
    parse_float_grid,
    raw_coefficients_from_standardized,
    resolve_output_dir,
    save_run_artifacts,
    transform_features,
    transform_target,
)


METHOD_NAME = "pooled_lasso"
DEFAULT_ALPHA_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]


def fit_lasso_model(X_train, y_train, alpha: float, *, max_iter: int, seed: int) -> Lasso:
    model = Lasso(alpha=alpha, fit_intercept=True, max_iter=max_iter, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        model.fit(X_train, y_train)
    if model.n_iter_ >= max_iter:
        raise RuntimeError(f"Lasso did not converge at alpha={alpha} after {max_iter} iterations")
    return model


def tune_alpha(train_df, feature_cols, target: str, alpha_grid: list[float], *, max_iter: int, seed: int) -> tuple[float, list[dict[str, float]]]:
    if len(alpha_grid) == 1:
        return alpha_grid[0], [{"alpha": float(alpha_grid[0]), "mean_rmse": float("nan")}]

    score_rows: list[dict[str, float]] = []
    best_alpha = alpha_grid[0]
    best_rmse = float("inf")

    for alpha in alpha_grid:
        y_true_parts = []
        y_pred_parts = []
        for _, inner_train_df, inner_val_df in inner_country_folds(train_df):
            X_inner_train_raw, y_inner_train = get_xy(inner_train_df, feature_cols, target)
            X_inner_val_raw, y_inner_val = get_xy(inner_val_df, feature_cols, target)

            bundle = fit_standardizer(X_inner_train_raw, y_inner_train, standardize_y=True)
            X_inner_train = transform_features(X_inner_train_raw, bundle)
            X_inner_val = transform_features(X_inner_val_raw, bundle)

            model = fit_lasso_model(X_inner_train, transform_target(y_inner_train, bundle), alpha, max_iter=max_iter, seed=seed)
            y_pred = inverse_target(model.predict(X_inner_val), bundle)
            y_true_parts.append(y_inner_val)
            y_pred_parts.append(y_pred)

        rmse = compute_metrics(
            y_true=np.concatenate(y_true_parts),
            y_pred=np.concatenate(y_pred_parts),
        )["rmse"]
        score_rows.append({"alpha": float(alpha), "mean_rmse": float(rmse)})
        if rmse < best_rmse - 1e-12 or (abs(rmse - best_rmse) <= 1e-12 and alpha < best_alpha):
            best_alpha = alpha
            best_rmse = rmse

    return best_alpha, score_rows


def main() -> None:
    parser = build_common_parser("Pooled lasso baseline with inner leave-one-country-out tuning.")
    parser.add_argument("--alpha-grid", nargs="*", default=None)
    parser.add_argument("--max-iter", type=int, default=20000)
    args = parser.parse_args()

    alpha_grid = parse_float_grid(args.alpha_grid, DEFAULT_ALPHA_GRID)
    df = load_option_a_panel(args.sample)
    feature_cols = get_feature_columns()
    output_dir = resolve_output_dir(METHOD_NAME, args.sample, args.target, args.output_dir)

    fold_metrics: list[dict[str, object]] = []
    predictions: list[dict[str, object]] = []
    fold_coefs: list[dict[str, object]] = []
    tuning_rows: list[dict[str, object]] = []

    for fold_id, held_out_country, train_df, test_df in outer_country_folds(df, args.max_folds):
        best_alpha, score_rows = tune_alpha(
            train_df,
            feature_cols,
            args.target,
            alpha_grid,
            max_iter=args.max_iter,
            seed=args.seed + fold_id,
        )
        for score_row in score_rows:
            tuning_rows.append({"fold_id": fold_id, "held_out_country": held_out_country, **score_row})

        X_train_raw, y_train = get_xy(train_df, feature_cols, args.target)
        X_test_raw, y_test = get_xy(test_df, feature_cols, args.target)
        bundle = fit_standardizer(X_train_raw, y_train, standardize_y=True)
        X_train = transform_features(X_train_raw, bundle)
        X_test = transform_features(X_test_raw, bundle)

        model = fit_lasso_model(X_train, transform_target(y_train, bundle), best_alpha, max_iter=args.max_iter, seed=args.seed + fold_id)
        y_pred = inverse_target(model.predict(X_test), bundle)
        raw_intercept, raw_coef = raw_coefficients_from_standardized(model.coef_, model.intercept_, bundle)

        metrics = compute_metrics(y_test, y_pred)
        fold_metrics.append(
            {
                "fold_id": fold_id,
                "held_out_country": held_out_country,
                "selected_alpha": float(best_alpha),
                "n_nonzero": int((abs(model.coef_) > 1e-10).sum()),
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
                fit_label="outer_fold",
                feature_cols=feature_cols,
                intercept=raw_intercept,
                coef=raw_coef,
                extra={"fold_id": fold_id, "held_out_country": held_out_country, "selected_alpha": float(best_alpha)},
            )
        )

    full_alpha, full_score_rows = tune_alpha(
        df,
        feature_cols,
        args.target,
        alpha_grid,
        max_iter=args.max_iter,
        seed=args.seed,
    )
    X_full_raw, y_full = get_xy(df, feature_cols, args.target)
    full_bundle = fit_standardizer(X_full_raw, y_full, standardize_y=True)
    X_full = transform_features(X_full_raw, full_bundle)
    full_model = fit_lasso_model(X_full, transform_target(y_full, full_bundle), full_alpha, max_iter=args.max_iter, seed=args.seed)
    full_intercept, full_coef = raw_coefficients_from_standardized(full_model.coef_, full_model.intercept_, full_bundle)
    full_sample_coefficients = coefficient_rows(
        "full_sample",
        feature_cols,
        full_intercept,
        full_coef,
        extra={"selected_alpha": float(full_alpha)},
    )

    config = {
        "method": METHOD_NAME,
        "sample": args.sample,
        "target": args.target,
        "feature_count": len(feature_cols),
        "alpha_grid": alpha_grid,
        "max_iter": args.max_iter,
        "seed": args.seed,
        "max_folds": args.max_folds,
    }
    summary = {
        "method": METHOD_NAME,
        "n_outer_folds": len(fold_metrics),
        "selected_alpha_full_sample": float(full_alpha),
        "n_nonzero_full_sample": int((abs(full_model.coef_) > 1e-10).sum()),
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
