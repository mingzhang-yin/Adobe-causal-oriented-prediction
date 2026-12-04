#!/usr/bin/env python3

from __future__ import annotations

import warnings

import numpy as np
from scipy.linalg import qr
from statsmodels.regression.mixed_linear_model import MixedLM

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


METHOD_NAME = "mixed_effects"


def fit_random_intercept_fgls(X_train, y_train, groups, *, max_iter: int, tol: float = 1e-8):
    groups = np.asarray(groups, dtype=object)
    X_aug = np.column_stack([np.ones(X_train.shape[0]), X_train])
    intercept_init, coef_init = solve_ols_with_intercept(X_train, y_train)
    beta = np.concatenate([[intercept_init], coef_init])
    unique_groups = np.unique(groups)

    sigma2 = 1.0
    tau2 = 0.0
    converged = False
    for iteration in range(1, max_iter + 1):
        resid = y_train - X_aug @ beta

        group_means = np.array([resid[groups == group].mean() for group in unique_groups], dtype=float)
        group_sizes = np.array([(groups == group).sum() for group in unique_groups], dtype=float)
        overall_mean = float(np.mean(resid))
        ssw = 0.0
        for group, mean_g in zip(unique_groups, group_means):
            group_resid = resid[groups == group]
            ssw += float(np.sum((group_resid - mean_g) ** 2))

        n_obs = float(len(resid))
        n_groups = float(len(unique_groups))
        sigma2 = max(ssw / max(n_obs - n_groups, 1.0), 1e-8)
        msb_num = float(np.sum(group_sizes * (group_means - overall_mean) ** 2))
        msb = msb_num / max(n_groups - 1.0, 1.0)
        n_bar = (n_obs - float(np.sum(group_sizes ** 2)) / max(n_obs, 1.0)) / max(n_groups - 1.0, 1.0)
        tau2 = max((msb - sigma2) / max(n_bar, 1e-8), 0.0)

        xtwx = np.zeros((X_aug.shape[1], X_aug.shape[1]), dtype=float)
        xtwy = np.zeros(X_aug.shape[1], dtype=float)
        sigma2_safe = max(sigma2, 1e-8)
        for group in unique_groups:
            mask = groups == group
            Xg = X_aug[mask]
            yg = y_train[mask]
            n_g = Xg.shape[0]
            if tau2 <= 1e-12:
                inv_omega = np.eye(n_g) / sigma2_safe
            else:
                kappa = tau2 / (sigma2_safe * (sigma2_safe + n_g * tau2))
                inv_omega = (np.eye(n_g) / sigma2_safe) - kappa * np.ones((n_g, n_g), dtype=float)
            xtwx += Xg.T @ inv_omega @ Xg
            xtwy += Xg.T @ inv_omega @ yg

        beta_new, _, _, _ = np.linalg.lstsq(xtwx, xtwy, rcond=None)
        if np.linalg.norm(beta_new - beta) <= tol:
            beta = beta_new
            converged = True
            break
        beta = beta_new

    return {
        "intercept_scaled": float(beta[0]),
        "coef_scaled": np.asarray(beta[1:], dtype=float),
        "fit_method": "fgls_fallback",
        "converged": int(converged),
        "random_intercept_variance": float(tau2),
        "residual_variance": float(sigma2),
        "iterations": int(iteration),
    }


def fit_random_intercept_mixed_model(X_train, y_train, groups, *, max_iter: int, methods: list[str]):
    X_train = np.asarray(X_train, dtype=float)
    centered = X_train - X_train.mean(axis=0)
    _, r, pivots = qr(centered, mode="economic", pivoting=True)
    diagonal = np.abs(np.diag(r))
    threshold = np.finfo(float).eps * max(centered.shape) * (diagonal.max() if diagonal.size else 0.0)
    rank = int(np.sum(diagonal > threshold))
    retained = sorted(int(index) for index in pivots[:rank])
    dropped = sorted(set(range(X_train.shape[1])) - set(retained))
    X_fit = X_train[:, retained]
    exog = np.column_stack([np.ones(X_fit.shape[0]), X_fit])
    model = MixedLM(endog=y_train, exog=exog, groups=np.asarray(groups, dtype=object))
    last_error = None
    for method in methods:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = model.fit(reml=False, method=method, maxiter=max_iter, disp=False)
            coef = np.zeros(X_train.shape[1], dtype=float)
            coef[retained] = np.asarray(result.fe_params[1:], dtype=float)
            fit = {
                "intercept_scaled": float(result.fe_params[0]),
                "coef_scaled": coef,
                "fit_method": f"statsmodels_{method}",
                "converged": int(bool(result.converged)),
                "random_intercept_variance": random_intercept_variance(result),
                "residual_variance": float(result.scale),
                "iterations": int(getattr(result, "iteration", 0) or 0),
                "dropped_predictor_indices": dropped,
            }
            if result.converged:
                return fit
            last_error = RuntimeError(f"statsmodels {method} did not converge")
        except Exception as exc:  # pragma: no cover
            last_error = exc
    fallback = fit_random_intercept_fgls(X_fit, y_train, groups, max_iter=max_iter)
    coef = np.zeros(X_train.shape[1], dtype=float)
    coef[retained] = fallback["coef_scaled"]
    fallback["coef_scaled"] = coef
    fallback["dropped_predictor_indices"] = dropped
    fallback["fallback_reason"] = str(last_error)
    return fallback


def random_intercept_variance(result) -> float:
    cov_re = np.asarray(result.cov_re)
    if cov_re.size == 0:
        return float("nan")
    return float(cov_re.reshape(-1)[0])


def main() -> None:
    parser = build_common_parser("Random-intercept mixed-effects baseline with leave-one-country-out evaluation.")
    parser.add_argument("--max-iter", type=int, default=200)
    parser.add_argument("--fit-methods", nargs="*", default=["lbfgs", "powell"])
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

        result = fit_random_intercept_mixed_model(
            X_train,
            y_train,
            train_df["country"].astype(str).to_numpy(),
            max_iter=args.max_iter,
            methods=list(args.fit_methods),
        )

        intercept_scaled = float(result["intercept_scaled"])
        coef_scaled = np.asarray(result["coef_scaled"], dtype=float)
        y_pred = intercept_scaled + X_test @ coef_scaled
        raw_intercept, raw_coef = raw_coefficients_from_standardized(coef_scaled, intercept_scaled, bundle)

        metrics = compute_metrics(y_test, y_pred)
        fold_metrics.append(
            {
                "fold_id": fold_id,
                "held_out_country": held_out_country,
                "n_train": int(len(train_df)),
                "n_test": int(len(test_df)),
                "fit_method": result["fit_method"],
                "converged": int(result["converged"]),
                "random_intercept_variance": float(result["random_intercept_variance"]),
                "residual_variance": float(result["residual_variance"]),
                "iterations": int(result["iterations"]),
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
                extra={"fold_id": fold_id, "held_out_country": held_out_country, "fit_method": result["fit_method"]},
            )
        )

    X_full_raw, y_full = get_xy(df, feature_cols, args.target)
    full_bundle = fit_standardizer(X_full_raw, y_full, standardize_y=False)
    X_full = transform_features(X_full_raw, full_bundle)
    full_result = fit_random_intercept_mixed_model(
        X_full,
        y_full,
        df["country"].astype(str).to_numpy(),
        max_iter=args.max_iter,
        methods=list(args.fit_methods),
    )
    full_intercept, full_coef = raw_coefficients_from_standardized(
        np.asarray(full_result["coef_scaled"], dtype=float),
        float(full_result["intercept_scaled"]),
        full_bundle,
    )
    full_sample_coefficients = coefficient_rows(
        "full_sample",
        feature_cols,
        full_intercept,
        full_coef,
        extra={"fit_method": full_result["fit_method"], "converged": int(full_result["converged"])},
    )

    config = {
        "method": METHOD_NAME,
        "sample": args.sample,
        "target": args.target,
        "feature_count": len(feature_cols),
        "fit_methods": list(args.fit_methods),
        "max_iter": args.max_iter,
        "seed": args.seed,
        "max_folds": args.max_folds,
    }
    summary = {
        "method": METHOD_NAME,
        "n_outer_folds": len(fold_metrics),
        "full_sample_fit_method": full_result["fit_method"],
        "full_sample_converged": int(full_result["converged"]),
        "full_sample_random_intercept_variance": float(full_result["random_intercept_variance"]),
        "full_sample_residual_variance": float(full_result["residual_variance"]),
    }
    save_run_artifacts(output_dir, config, fold_metrics, predictions, fold_coefs, full_sample_coefficients, summary)

    overall_rmse = sum(item["rmse"] for item in fold_metrics) / max(len(fold_metrics), 1)
    print(f"Saved {METHOD_NAME} results to {output_dir}")
    print(f"  outer folds: {len(fold_metrics)}")
    print(f"  mean fold RMSE: {overall_rmse:.6f}")


if __name__ == "__main__":
    main()
