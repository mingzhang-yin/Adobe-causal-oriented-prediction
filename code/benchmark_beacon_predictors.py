#!/usr/bin/env python3
"""Fit the retained six-country, 27-predictor coefficient illustration."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark_environment_splits import evaluate_one
from common import (
    OPTION_A_COUNTRIES, RESULTS_DIR, RAW_DIR, SAMPLE_TO_FILE, get_feature_columns,
    load_option_a_panel, source_key, write_json,
)

METHODS = ["pooled_ols", "pooled_lasso", "mixed_effects", "anchor_regression", "coco_cmaes"]
TARGET = "future_13w_twp_geomean"
TRAIN_COUNTRIES = ["US", "DE", "BR", "CA", "MX", "ES"]


def fit_one(panel, target, features, train_countries, test_countries, method, fold, seed):
    train = panel.loc[panel.country.isin(train_countries)].copy()
    test = panel.loc[panel.country.isin(test_countries)].copy()
    assert set(train.row_id).isdisjoint(test.row_id)
    # An unobserved status contrast has no estimable coefficient. Remove every
    # constant training column before optimization, and restore it with zero slope.
    dropped = [name for name in features if train[name].std(ddof=0) < 1e-12]
    active = [name for name in features if name not in dropped]
    pred, country, metrics, coefficients, diagnostics = evaluate_one(
        method, fold, train, test, active, target, seed
    )
    raw = coefficients.set_index("term").coefficient.to_dict()
    raw.update({name: 0.0 for name in dropped})
    assert set(pred.row_id) == set(test.row_id) and pred.row_id.is_unique
    assert set(pred.country) == set(test_countries)
    check = raw["intercept"] + test[features].to_numpy(dtype=float) @ np.array([raw[name] for name in features])
    np.testing.assert_allclose(check, pred.y_pred, rtol=1e-8, atol=1e-5)
    diagnostics.update({
        "constant_training_columns": dropped,
        "active_features": active,
        "status_levels_in_training": sorted(train.is_treated_country.astype(int).unique().tolist()),
        "post_levels_in_training": sorted(train.post_treatment.astype(int).unique().tolist()),
        "train_countries": train_countries,
        "test_countries": test_countries,
        "n_train": len(train),
    })
    # Record individual-country validation folds without a status contrast.
    diagnostics["inner_holdouts_without_status_variation"] = [
        c for c in train_countries
        if train.loc[train.country.astype(str) != c, "is_treated_country"].nunique() < 2
    ]
    return {
        "predictions": pred.drop(columns=["split", "method"]).to_dict("records"),
        "coefficients": raw,
        "diagnostics": diagnostics,
        "metrics": metrics,
    }



def main():
    panel = load_option_a_panel("main")
    base = get_feature_columns()
    addition = ["is_treated_country", "post_treatment"]
    features = base + addition
    test_countries = [c for c in OPTION_A_COUNTRIES if c not in TRAIN_COUNTRIES]
    assert panel.row_id.is_unique and not panel[features + [TARGET]].isna().any().any()
    sources = [SAMPLE_TO_FILE["main"], *sorted(Path(__file__).parent.glob("*.py"))]
    dictionary = RAW_DIR / "variable_dictionary.csv"
    if dictionary.exists():
        sources.append(dictionary)
    config = {
        "sample": "main", "seed": 1234, "targets": [TARGET],
        "bases": {"full25": base}, "additions": {"status_post": addition},
        "protocols": {"balanced_a": [["balanced_a", TRAIN_COUNTRIES, test_countries]]},
        "methods": METHODS,
        "fingerprints": {source_key(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "coco_settings": {"lambda_r": 0.01, "sigma0": 0.02, "maxiter": 500, "init": "erm"},
    }
    output = RESULTS_DIR / "beacon_predictors/main"
    cache = output / "fits"
    cache.mkdir(parents=True, exist_ok=True)
    config_path = output / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Configuration changed; use a fresh ADOBE_RESULTS_DIR.")
    write_json(config_path, config)
    metrics = []
    for method in METHODS:
        path = cache / f"{TARGET}__full25__status_post__balanced_a__balanced_a__{method}.json"
        if path.exists():
            result = json.loads(path.read_text())
        else:
            result = fit_one(panel, TARGET, features, TRAIN_COUNTRIES, test_countries,
                             method, "balanced_a", 1234)
            write_json(path, result)
        metrics.append({"method": method, **result["metrics"]})
        print(f"Fitted {method}", flush=True)
    pd.DataFrame(metrics).to_csv(output / "method_metrics.csv", index=False)
    print(f"Saved coefficient illustration fits to {output}")


if __name__ == "__main__":
    main()
