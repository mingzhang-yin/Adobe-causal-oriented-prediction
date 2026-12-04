#!/usr/bin/env python3

from __future__ import annotations

import numpy as np

from coco_core import build_environments, fit_coco_cmaes
from common import (
    build_common_parser,
    coefficient_rows,
    compute_metrics,
    fit_standardizer,
    get_feature_columns,
    get_known_exogenous_indices,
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


METHOD_NAME = "coco_cmaes"
DEFAULT_LAMBDA_GRID = [0.01]


def fit_coco_on_dataframe(train_df, feature_cols, target: str, *, lambda_r: float, args, seed: int):
    X_train_raw, y_train_raw = get_xy(train_df, feature_cols, target)
    bundle = fit_standardizer(X_train_raw, y_train_raw, standardize_y=True)
    X_train = transform_features(X_train_raw, bundle)
    y_train = transform_target(y_train_raw, bundle)
    environments = build_environments(X_train, y_train, train_df["country"].astype(str).to_numpy())
    known_exog_idx = get_known_exogenous_indices(feature_cols)
    result = fit_coco_cmaes(
        environments,
        lambda_r=lambda_r,
        eq20_weight=args.eq20_weight,
        known_exogenous_idx=known_exog_idx,
        use_known_exogenous=not args.no_known_exogenous,
        seed=seed,
        init=args.init,
        sigma0=args.cma_sigma0,
        maxiter=args.cma_maxiter,
        popsize=args.cma_popsize,
    )
    return bundle, result


def tune_lambda(train_df, feature_cols, target: str, lambda_grid: list[float], *, args, seed: int):
    if len(lambda_grid) == 1:
        return lambda_grid[0], [{"lambda_r": float(lambda_grid[0]), "mean_rmse": float("nan")}]

    best_lambda = lambda_grid[0]
    best_rmse = float("inf")
    score_rows = []
    for idx, lambda_r in enumerate(lambda_grid):
        y_true_parts = []
        y_pred_parts = []
        for inner_fold, (_, inner_train_df, inner_val_df) in enumerate(inner_country_folds(train_df), start=1):
            bundle, result = fit_coco_on_dataframe(
                inner_train_df,
                feature_cols,
                target,
                lambda_r=lambda_r,
                args=args,
                seed=seed + idx * 100 + inner_fold,
            )
            X_val_raw, y_val = get_xy(inner_val_df, feature_cols, target)
            X_val = transform_features(X_val_raw, bundle)
            y_pred = inverse_target(X_val @ result.alpha, bundle)
            y_true_parts.append(y_val)
            y_pred_parts.append(y_pred)

        rmse = compute_metrics(np.concatenate(y_true_parts), np.concatenate(y_pred_parts))["rmse"]
        score_rows.append({"lambda_r": float(lambda_r), "mean_rmse": float(rmse)})
        if rmse < best_rmse - 1e-12 or (abs(rmse - best_rmse) <= 1e-12 and lambda_r < best_lambda):
            best_lambda = lambda_r
            best_rmse = rmse

    return best_lambda, score_rows


def main() -> None:
    parser = build_common_parser("CoCo baseline optimized by CMA-ES with leave-one-country-out evaluation.")
    parser.add_argument("--lambda-grid", nargs="*", default=None)
    parser.add_argument("--eq20-weight", type=float, default=0.0)
    parser.add_argument("--init", choices=["erm", "zeros", "random"], default="erm")
    parser.add_argument("--cma-sigma0", type=float, default=0.02)
    parser.add_argument("--cma-maxiter", type=int, default=500)
    parser.add_argument("--cma-popsize", type=int, default=None)
    parser.add_argument("--nonzero-tol", type=float, default=1e-6)
    parser.add_argument("--no-known-exogenous", action="store_true")
    args = parser.parse_args()

    lambda_grid = parse_float_grid(args.lambda_grid, DEFAULT_LAMBDA_GRID)
    df = load_option_a_panel(args.sample)
    feature_cols = get_feature_columns()
    output_dir = resolve_output_dir(METHOD_NAME, args.sample, args.target, args.output_dir)

    fold_metrics: list[dict[str, object]] = []
    predictions: list[dict[str, object]] = []
    fold_coefs: list[dict[str, object]] = []
    tuning_rows: list[dict[str, object]] = []

    for fold_id, held_out_country, train_df, test_df in outer_country_folds(df, args.max_folds):
        best_lambda, score_rows = tune_lambda(
            train_df,
            feature_cols,
            args.target,
            lambda_grid,
            args=args,
            seed=args.seed + fold_id * 1000,
        )
        for score_row in score_rows:
            tuning_rows.append({"fold_id": fold_id, "held_out_country": held_out_country, **score_row})

        bundle, result = fit_coco_on_dataframe(
            train_df,
            feature_cols,
            args.target,
            lambda_r=best_lambda,
            args=args,
            seed=args.seed + fold_id,
        )
        X_test_raw, y_test = get_xy(test_df, feature_cols, args.target)
        X_test = transform_features(X_test_raw, bundle)
        y_pred = inverse_target(X_test @ result.alpha, bundle)
        raw_intercept, raw_coef = raw_coefficients_from_standardized(result.alpha, 0.0, bundle)

        metrics = compute_metrics(y_test, y_pred)
        fold_metrics.append(
            {
                "fold_id": fold_id,
                "held_out_country": held_out_country,
                "selected_lambda_r": float(best_lambda),
                "support_size": int((np.abs(result.alpha) > args.nonzero_tol).sum()),
                "objective": float(result.objective),
                "coco_term": float(result.coco_term),
                "risk_term": float(result.risk_term),
                "eq20_term": float(result.eq20_term),
                "iterations": int(result.iterations),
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
                extra={"fold_id": fold_id, "held_out_country": held_out_country, "selected_lambda_r": float(best_lambda)},
            )
        )

    full_lambda, full_score_rows = tune_lambda(
        df,
        feature_cols,
        args.target,
        lambda_grid,
        args=args,
        seed=args.seed,
    )
    full_bundle, full_result = fit_coco_on_dataframe(
        df,
        feature_cols,
        args.target,
        lambda_r=full_lambda,
        args=args,
        seed=args.seed,
    )
    full_intercept, full_coef = raw_coefficients_from_standardized(full_result.alpha, 0.0, full_bundle)
    full_sample_coefficients = coefficient_rows(
        "full_sample",
        feature_cols,
        full_intercept,
        full_coef,
        extra={"selected_lambda_r": float(full_lambda), "support_size": int((np.abs(full_result.alpha) > args.nonzero_tol).sum())},
    )

    config = {
        "method": METHOD_NAME,
        "sample": args.sample,
        "target": args.target,
        "feature_count": len(feature_cols),
        "lambda_grid": lambda_grid,
        "eq20_weight": args.eq20_weight,
        "init": args.init,
        "cma_sigma0": args.cma_sigma0,
        "cma_maxiter": args.cma_maxiter,
        "cma_popsize": args.cma_popsize,
        "use_known_exogenous": not args.no_known_exogenous,
        "seed": args.seed,
        "max_folds": args.max_folds,
    }
    summary = {
        "method": METHOD_NAME,
        "n_outer_folds": len(fold_metrics),
        "selected_lambda_r_full_sample": float(full_lambda),
        "full_sample_objective": float(full_result.objective),
        "full_sample_coco_term": float(full_result.coco_term),
        "full_sample_risk_term": float(full_result.risk_term),
        "full_sample_eq20_term": float(full_result.eq20_term),
        "full_sample_support_size": int((np.abs(full_result.alpha) > args.nonzero_tol).sum()),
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
