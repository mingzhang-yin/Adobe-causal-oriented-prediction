"""Refitted, synchronized calendar-block intervals for the saved panel-C CoCo fit."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd

from benchmark_environment_splits import fit_method
from common import (RAW_DIR, RESULTS_DIR, SAMPLE_TO_FILE, load_option_a_panel,
                    raw_coefficients_from_standardized, source_key, resolve_source)


TARGET = "future_13w_twp_geomean"
FIT_STEM = f"{TARGET}__full25__status_post__balanced_a__balanced_a__coco_cmaes"
OUTPUT = RESULTS_DIR / "beacon_predictors/coefficient_bootstrap_seed1234"
WORKER = {}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sampled_calendar(n_weeks, block_weeks, replicate, seed=20261203):
    rng = np.random.default_rng(np.random.SeedSequence([seed, block_weeks, replicate]))
    starts = rng.integers(0, n_weeks, size=int(np.ceil(n_weeks / block_weeks)))
    return ((starts[:, None] + np.arange(block_weeks)) % n_weeks).ravel()[:n_weeks]


def estimable_slopes(x):
    """Which slopes are identified by the centered linear design, not a penalty."""
    x = np.asarray(x, dtype=float)
    scale = x.std(axis=0)
    z = (x - x.mean(axis=0)) / np.where(scale > 1e-12, scale, 1.0)
    _, singular, vt = np.linalg.svd(z, full_matrices=False)
    tolerance = singular[0] * max(z.shape) * np.finfo(float).eps
    rank = int(np.sum(singular > tolerance))
    identified = np.sum(vt[rank:] ** 2, axis=0) < 1e-10
    return identified & (scale > 1e-12), rank


def excludes_zero(low, high):
    return np.isfinite(low) and np.isfinite(high) and (low > 0 or high < 0)


def fit_slopes(train, features):
    dropped = [name for name in features if train[name].std(ddof=0) < 1e-12]
    active = [name for name in features if name not in dropped]
    bundle, intercept, coef, diagnostics = fit_method("coco_cmaes", train, active, TARGET, 1234)
    raw_intercept, raw_active = raw_coefficients_from_standardized(coef, intercept, bundle)
    raw = dict(zip(active, raw_active))
    raw.update({name: 0.0 for name in dropped})
    identified, rank = estimable_slopes(train[features].to_numpy(float))
    return raw_intercept, np.array([raw[name] for name in features]), identified, rank, dropped, diagnostics


def initialize_worker(train, features, fixed_scale, bootstrap_seed):
    WORKER.update(train=train, features=features, fixed_scale=fixed_scale, bootstrap_seed=bootstrap_seed)
    WORKER["groups"] = [group.sort_values("week_index")
                        for _, group in train.groupby("country", sort=False, observed=True)]
    calendar = WORKER["groups"][0].week_index.to_numpy()
    for group in WORKER["groups"]:
        np.testing.assert_array_equal(group.week_index, calendar)


def bootstrap_fit(task):
    block_weeks, replicate = task
    start = time.monotonic()
    indices = sampled_calendar(len(WORKER["groups"][0]), block_weeks, replicate,
                               WORKER["bootstrap_seed"])
    train = pd.concat([group.iloc[indices] for group in WORKER["groups"]], ignore_index=True)
    intercept, raw, identified, rank, dropped, diagnostics = fit_slopes(train, WORKER["features"])
    standardized = raw * WORKER["fixed_scale"]
    if not np.isfinite(standardized).all() or not np.isfinite(intercept):
        raise ValueError(f"Nonfinite bootstrap coefficients: {task}")
    return {
        "block_weeks": block_weeks, "replicate": replicate,
        "calendar_positions": indices.tolist(), "n_rows": len(train),
        "raw_intercept": intercept, "raw_slopes": raw.tolist(),
        "standardized_slopes": standardized.tolist(), "estimable_slopes": identified.tolist(),
        "centered_design_rank": rank, "dropped_constants": dropped,
        "diagnostics": diagnostics, "seconds": time.monotonic() - start,
    }


def summarize(output, config, reference, fixed_scale, original_identified):
    features = config["features"]
    comparison_path = RESULTS_DIR / "beacon_predictors/coefficient_bars_seed1234/coefficient_comparison.csv"
    comparison = pd.read_csv(comparison_path)
    descriptions = comparison.loc[(comparison.method == "coco_cmaes") &
                                  (comparison.addition == "status_post")].set_index("term")
    rows, all_slopes, audit = [], [], []
    for block in config["block_lengths"]:
        fits = [json.loads((output / "fits" / f"block{block}__{replicate:04d}.json").read_text())
                for replicate in range(config["n_bootstrap"])]
        values = np.asarray([fit["standardized_slopes"] for fit in fits])
        identified = np.asarray([fit["estimable_slopes"] for fit in fits])
        if not np.isfinite(values).all():
            raise ValueError("Invalid saved bootstrap values")
        low, high = np.quantile(values, [0.025, 0.975], axis=0)
        for j, feature in enumerate(features):
            point = reference["coefficients"][feature] * fixed_scale[j]
            np.testing.assert_allclose(point, descriptions.loc[feature, "standardized_coefficient"])
            invalid_count = int(np.sum(~identified[:, j]))
            # Do not present an identified-parameter CI when the linear design
            # cannot separate that slope in the original fit or a resampled fit.
            eligible = bool(original_identified[j] and invalid_count == 0)
            rows.append({
                "block_weeks": block, "term": feature,
                "description": descriptions.loc[feature, "description"],
                "standardized_coefficient": point,
                "ci_low": low[j] if eligible else np.nan,
                "ci_high": high[j] if eligible else np.nan,
                "algorithm_percentile_low": low[j], "algorithm_percentile_high": high[j],
                "bootstrap_median": float(np.median(values[:, j])),
                "bootstrap_sd": float(np.std(values[:, j], ddof=1)),
                "positive_fraction": float(np.mean(values[:, j] > 0)),
                "original_design_estimable": bool(original_identified[j]),
                "nonestimable_bootstrap_draws": invalid_count,
                "eligible_for_mark": eligible,
                "ci_excludes_zero": bool(eligible and excludes_zero(low[j], high[j])),
                "n_bootstrap": len(fits), "confidence_level": 0.95,
            })
        for fit in fits:
            audit.append({"block_weeks": block, "replicate": fit["replicate"],
                          "n_rows": fit["n_rows"], "centered_design_rank": fit["centered_design_rank"],
                          "dropped_constants": " ".join(fit["dropped_constants"]),
                          "iterations": fit["diagnostics"]["iterations"],
                          "objective": fit["diagnostics"]["objective"], "seconds": fit["seconds"]})
            all_slopes.extend({"block_weeks": block, "replicate": fit["replicate"], "term": feature,
                               "raw_coefficient": fit["raw_slopes"][j],
                               "standardized_coefficient": fit["standardized_slopes"][j],
                               "design_estimable": fit["estimable_slopes"][j]}
                              for j, feature in enumerate(features))
    summary = pd.DataFrame(rows)
    summary.to_csv(output / "coefficient_intervals.csv", index=False)
    pd.DataFrame(all_slopes).to_csv(output / "bootstrap_coefficients.csv", index=False)
    pd.DataFrame(audit).to_csv(output / "fit_audit.csv", index=False)
    marks = summary.loc[summary.ci_excludes_zero]
    print(marks[["block_weeks", "term", "standardized_coefficient", "ci_low", "ci_high"]].to_string(index=False), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--block-lengths", type=int, nargs="+", default=[13, 26])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--bootstrap-seed", type=int, default=20261203)
    args = parser.parse_args()
    if args.n_bootstrap < 200 or args.workers < 1:
        parser.error("Use at least 200 refits and at least one worker")
    source = RESULTS_DIR / "beacon_predictors/main"
    benchmark_config = json.loads((source / "config.json").read_text())
    path = source / "fits" / f"{FIT_STEM}.json"
    reference = json.loads(path.read_text())
    train_countries = reference["diagnostics"]["train_countries"]
    test_countries = reference["diagnostics"]["test_countries"]
    features = reference["diagnostics"]["active_features"]
    assert len(features) == 27 and benchmark_config["seed"] == 1234
    assert not set(train_countries) & set(test_countries)
    panel = load_option_a_panel("main")
    train = panel.loc[panel.country.isin(train_countries)].copy()
    assert len(train) == 906 and train.row_id.is_unique
    assert (train.groupby("country", observed=True).size() == 151).all()
    assert sha256(SAMPLE_TO_FILE["main"]) == benchmark_config["fingerprints"][source_key(SAMPLE_TO_FILE["main"])]
    fixed_scale = train[features].std(ddof=0).to_numpy() / train[TARGET].std(ddof=0)
    original_identified, rank = estimable_slopes(train[features].to_numpy(float))
    config = {
        "target": TARGET, "protocol": "balanced_a", "sample": "main", "addition": "status_post",
        "features": features, "train_countries": train_countries, "test_countries_excluded": test_countries,
        "n_train": len(train), "n_calendar_weeks": 151, "n_bootstrap": args.n_bootstrap,
        "block_lengths": args.block_lengths, "bootstrap_seed": args.bootstrap_seed, "optimizer_seed": 1234,
        "optimizer": "Existing CoCo-CMA-ES, 500 iterations, OLS init, scale 0.02, risk weight 0.01",
        "resampling": "Circular calendar blocks, identical sampled weeks in all six fixed training countries",
        "preprocessing": "Refit X/Y standardization and constant-column handling in every replicate",
        "reported_scale": "Raw bootstrap slopes times original training X SD / original training Y SD",
        "interval": "Approximate pointwise equal-tailed percentile 95%; no multiplicity correction",
        "mark_rule": "13-week CI excludes zero; no marker if slope nonestimable in original or any bootstrap design",
        "limitations": ["Conditional on selected countries, predictors, hyperparameters, and optimizer seed",
                       "Does not account for earlier specification search or population of new countries",
                       "Block bootstrap assumes adequate temporal dependence capture and approximate stability over sampled calendar",
                       "Nonconvex penalized estimator: nominal frequentist coverage is not established",
                       "Not causal inference; not an optimizer-seed confidence interval"],
        "original_centered_rank": rank,
        "source_fingerprints": {source_key(p): sha256(p) for p in [
            path, source / "config.json", SAMPLE_TO_FILE["main"],
            Path(__file__).resolve(), Path(__file__).with_name("common.py"),
            Path(__file__).with_name("coco_cmaes.py"), Path(__file__).with_name("coco_core.py"),
            Path(__file__).with_name("benchmark_environment_splits.py")
        ]},
    }
    output = args.output
    (output / "fits").mkdir(parents=True, exist_ok=True)
    config_path = output / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError("Bootstrap configuration changed; use a fresh output directory")
    else:
        write_json(config_path, config)
    reproduced = fit_slopes(train, features)
    np.testing.assert_allclose(reproduced[0], reference["coefficients"]["intercept"], rtol=1e-9, atol=1e-7)
    np.testing.assert_allclose(reproduced[1], [reference["coefficients"][f] for f in features],
                               rtol=1e-9, atol=1e-9)
    print("Original panel-C seed-1234 coefficients reproduced exactly.", flush=True)
    tasks = [(block, replicate) for block in args.block_lengths for replicate in range(args.n_bootstrap)
             if not (output / "fits" / f"block{block}__{replicate:04d}.json").exists()]
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=initialize_worker,
                             initargs=(train, features, fixed_scale, args.bootstrap_seed)) as pool:
        futures = {pool.submit(bootstrap_fit, task): task for task in tasks}
        for completed, future in enumerate(as_completed(futures), start=1):
            task = futures[future]
            result = future.result()
            write_json(output / "fits" / f"block{task[0]}__{task[1]:04d}.json", result)
            if completed % 100 == 0 or completed == len(tasks):
                elapsed = time.monotonic() - started
                eta = elapsed / completed * (len(tasks) - completed)
                print(f"{completed}/{len(tasks)} new refits; elapsed {elapsed:.0f}s; estimated remaining {eta:.0f}s", flush=True)
    summary = summarize(output, config, reference, fixed_scale, original_identified)
    for source_name, digest in config["source_fingerprints"].items():
        assert sha256(resolve_source(source_name)) == digest
    write_json(output / "validation.json", {
        "passed": True, "source_fit_reproduced": True, "original_sources_unchanged": True,
        "test_outcomes_used": False, "n_refits": args.n_bootstrap * len(args.block_lengths),
        "interval_rows": len(summary), "n_train_per_refit": 906,
        "marked_terms_13_weeks": summary.loc[(summary.block_weeks == 13) & summary.ci_excludes_zero, "term"].tolist(),
        "withheld_terms_13_weeks": summary.loc[(summary.block_weeks == 13) & ~summary.eligible_for_mark, "term"].tolist(),
    })
    print(f"Saved coefficient intervals to {output}", flush=True)


if __name__ == "__main__":
    main()
