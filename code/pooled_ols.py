#!/usr/bin/env python3

from __future__ import annotations

from common import (
    build_common_parser,
    coefficient_rows,
    compute_metrics,
    fit_standardizer,
    get_feature_columns,
    get_xy,
    load_option_a_panel,
    model_frame_columns,
    outer_country_folds,
    raw_coefficients_from_standardized,
    resolve_output_dir,
    save_run_artifacts,
    solve_ols_with_intercept,
    transform_features,
)


METHOD_NAME = "pooled_ols"


def main() -> None:
    parser = build_common_parser("Pooled OLS baseline with leave-one-country-out evaluation.")
    args = parser.parse_args()

    df = load_option_a_panel(args.sample)
    feature_cols = get_feature_columns()
    output_dir = resolve_output_dir(METHOD_NAME, args.sample, args.target, args.output_dir)

    fold_metrics: list[dict[str, object]] = []
    predictions: list[dict[str, object]] = []
    fold_coefs: list[dict[str, object]] = []

    for fold_id, held_out_country, train_df, test_df in outer_country_folds(df, args.max_folds):
        X_train_raw, y_train = get_xy(train_df, feature_cols, args.target)
        X_test_raw, y_test = get_xy(test_df, feature_cols, args.target)

        bundle = fit_standardizer(X_train_raw, y_train, standardize_y=False)
        X_train = transform_features(X_train_raw, bundle)
        X_test = transform_features(X_test_raw, bundle)

        intercept_scaled, coef_scaled = solve_ols_with_intercept(X_train, y_train)
        y_pred = intercept_scaled + X_test @ coef_scaled
        raw_intercept, raw_coef = raw_coefficients_from_standardized(coef_scaled, intercept_scaled, bundle)

        metrics = compute_metrics(y_test, y_pred)
        fold_metrics.append(
            {
                "fold_id": fold_id,
                "held_out_country": held_out_country,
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
                extra={"fold_id": fold_id, "held_out_country": held_out_country},
            )
        )

    X_full_raw, y_full = get_xy(df, feature_cols, args.target)
    full_bundle = fit_standardizer(X_full_raw, y_full, standardize_y=False)
    X_full = transform_features(X_full_raw, full_bundle)
    full_intercept_scaled, full_coef_scaled = solve_ols_with_intercept(X_full, y_full)
    full_intercept, full_coef = raw_coefficients_from_standardized(full_coef_scaled, full_intercept_scaled, full_bundle)
    full_sample_coefficients = coefficient_rows("full_sample", feature_cols, full_intercept, full_coef)

    config = {
        "method": METHOD_NAME,
        "sample": args.sample,
        "target": args.target,
        "feature_count": len(feature_cols),
        "seed": args.seed,
        "max_folds": args.max_folds,
    }
    summary = {
        "method": METHOD_NAME,
        "n_outer_folds": len(fold_metrics),
    }
    save_run_artifacts(output_dir, config, fold_metrics, predictions, fold_coefs, full_sample_coefficients, summary)

    overall_rmse = sum(item["rmse"] for item in fold_metrics) / max(len(fold_metrics), 1)
    print(f"Saved {METHOD_NAME} results to {output_dir}")
    print(f"  outer folds: {len(fold_metrics)}")
    print(f"  mean fold RMSE: {overall_rmse:.6f}")


if __name__ == "__main__":
    main()
