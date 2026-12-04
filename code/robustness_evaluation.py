"""Predictor shift diagnostics and synchronized calendar-block uncertainty."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance


def predictor_shift(train, test, features, *, seed=1234, n_projections=128):
    """Sliced W2 with training-only scaling and no outcome information.

    Quantile integration approximates each projected one-dimensional W2.
    Constants and exact duplicate columns are determined from training only.
    """
    raw = train[features].to_numpy(dtype=float)
    active = []
    for j in range(raw.shape[1]):
        if raw[:, j].std() < 1e-12:
            continue
        if not any(np.array_equal(raw[:, j], raw[:, k]) for k in active):
            active.append(j)
    if not active:
        raise ValueError("No variable training predictors for shift measurement")
    names = [features[j] for j in active]
    x = raw[:, active]
    mean, scale = x.mean(axis=0), x.std(axis=0)
    x = (x - mean) / scale
    z = (test[names].to_numpy(dtype=float) - mean) / scale
    directions = np.random.default_rng(seed).normal(size=(len(active), n_projections))
    directions /= np.linalg.norm(directions, axis=0)
    quantiles = (np.arange(256) + 0.5) / 256
    qx = np.quantile(x @ directions, quantiles, axis=0)
    qz = np.quantile(z @ directions, quantiles, axis=0)
    marginal = [wasserstein_distance(x[:, j], z[:, j]) for j in range(x.shape[1])]
    detail = pd.DataFrame({"feature": names, "standardized_w1": marginal})
    summary = {
        "shift_sw2": float(np.sqrt(np.mean((qx - qz) ** 2))),
        "shift_mean_marginal_w1": float(np.mean(marginal)),
        "shift_dimension": len(active),
        "shift_unseen_constant_columns": " ".join(
            features[j] for j in range(raw.shape[1])
            if raw[:, j].std() < 1e-12
            and not np.allclose(test[features[j]], raw[0, j])
        ),
    }
    return summary, detail


def circular_block_weights(n_weeks, block_length, n_bootstrap, seed):
    """Counts for uniform circular moving-block resampling of the calendar."""
    if not 1 <= block_length <= n_weeks:
        raise ValueError("Block length must be between one and the calendar length")
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n_weeks, size=(n_bootstrap, int(np.ceil(n_weeks / block_length))))
    indices = ((starts[:, :, None] + np.arange(block_length)) % n_weeks).reshape(n_bootstrap, -1)
    indices = indices[:, :n_weeks]
    weights = np.zeros((n_bootstrap, n_weeks), dtype=float)
    np.add.at(weights, (np.arange(n_bootstrap)[:, None], indices), 1)
    return weights / n_weeks


def error_cube(predictions):
    """Return squared error [training draw, calendar week, test country]."""
    key = ["draw", "week_index", "country"]
    if predictions.duplicated(key).any():
        raise ValueError("Duplicate prediction keys")
    draws = sorted(predictions.draw.unique())
    weeks = sorted(predictions.week_index.unique())
    countries = sorted(predictions.country.unique())
    index = pd.MultiIndex.from_product([draws, weeks, countries], names=key)
    values = predictions.assign(squared_error=(predictions.y_true - predictions.y_pred) ** 2)
    array = values.set_index(key).squared_error.reindex(index).to_numpy()
    if not np.isfinite(array).all():
        raise ValueError("Bootstrap requires a balanced, finite test calendar for every draw")
    if len(weeks) > 1 and not np.all(np.diff(weeks) == 1):
        raise ValueError("Test calendar must be consecutive")
    return array.reshape(len(draws), len(weeks), len(countries)), countries


def summarize_uncertainty(predictions, *, n_bootstrap=2000, seed=1234):
    """Separate percentile CIs; no method differences and no model refitting.

    For repeated training draws, average each draw's RMSE and worst-country
    RMSE, not the errors of an ensemble. Each bootstrap uses the same calendar
    weights across all countries and draws, preserving shared shocks.
    """
    summaries, country_rows, draw_rows = [], [], []
    for method, part in predictions.groupby("method", sort=False):
        errors, countries = error_cube(part)
        country_rmse = np.sqrt(errors.mean(axis=1))
        overall = np.sqrt(errors.mean(axis=(1, 2)))
        worst = country_rmse.max(axis=1)
        for i, draw in enumerate(sorted(part.draw.unique())):
            draw_rows.append({"method": method, "draw": int(draw), "overall_rmse": overall[i],
                              "worst_country_rmse": worst[i], "worst_country": countries[country_rmse[i].argmax()]})
        for length in (13, 26):
            weights = circular_block_weights(errors.shape[1], length, n_bootstrap, seed + length)
            boot_country = np.sqrt(np.einsum("bt,rtc->brc", weights, errors, optimize=True))
            boot_overall = np.sqrt(np.mean(boot_country ** 2, axis=2)).mean(axis=1)
            boot_worst = boot_country.max(axis=2).mean(axis=1)
            for metric, value, boots in [
                ("overall_rmse", overall.mean(), boot_overall),
                ("worst_country_rmse", worst.mean(), boot_worst),
            ]:
                low, high = np.quantile(boots, [0.025, 0.975])
                summaries.append({"method": method, "metric": metric, "estimate": value,
                                  "ci_low": low, "ci_high": high, "block_weeks": length,
                                  "n_bootstrap": n_bootstrap, "n_draws": errors.shape[0],
                                  "n_test_weeks": errors.shape[1], "n_test_countries": errors.shape[2]})
            for i, country in enumerate(countries):
                low, high = np.quantile(boot_country[:, :, i].mean(axis=1), [0.025, 0.975])
                country_rows.append({"method": method, "country": country,
                                     "rmse": country_rmse[:, i].mean(), "ci_low": low,
                                     "ci_high": high, "block_weeks": length})
    return pd.DataFrame(summaries), pd.DataFrame(country_rows), pd.DataFrame(draw_rows)
