"""Run A (country shift), B (diversity), then C (country and time) separately."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from benchmark_environment_splits import evaluate_one
from common import (OPTION_A_COUNTRIES, ROOT, RAW_DIR, RESULTS_DIR, SAMPLE_TO_FILE, source_key,
                    get_feature_columns, load_option_a_panel, write_json)
from robustness_evaluation import predictor_shift, summarize_uncertainty

TARGET = "future_13w_twp_geomean"
METHODS = ["pooled_ols", "pooled_lasso", "mixed_effects", "anchor_regression", "coco_cmaes"]
FEATURES = [x for x in get_feature_columns() if not x.startswith("snapshot_")] + [
    "is_treated_country", "post_treatment"]
OUTPUT = RESULTS_DIR / "predictive_robustness"
SEED = 1234
K_VALUES = (3, 4, 6, 8)


def country_partitions(panel, partition_seed=SEED):
    rng = np.random.default_rng(partition_seed)
    treated = [c for c in OPTION_A_COUNTRIES if panel.loc[panel.country == c, "is_treated_country"].iloc[0]]
    controls = [c for c in OPTION_A_COUNTRIES if c not in treated]
    treated = list(rng.permutation(treated))
    controls = list(rng.permutation(controls))
    tests = [treated[:2] + controls[:2], treated[2:3] + controls[2:5], treated[3:] + controls[5:]]
    assert sorted(sum(tests, [])) == sorted(OPTION_A_COUNTRIES)
    return {f"group_{i+1}": {"train": [c for c in OPTION_A_COUNTRIES if c not in test], "test": test}
            for i, test in enumerate(tests)}


def diversity_training(pool, k, draw, group_number):
    """288 rows, 96 identical calendar weeks, 3 countries per week at every K.

    Eight 12-week blocks contain three countries each. Cycling K countries
    through 24 country-block slots gives exactly 288/K observations per country.
    The same block selection is used for every K in a draw. No lag is rebuilt
    after sampling; lag values retain their original historical meaning.
    """
    rng = np.random.default_rng(SEED + 1000 * group_number + draw)
    weeks = np.sort(pool.week_index.unique())
    offset = int(rng.integers(0, len(weeks) - 144 + 1))
    blocks = weeks[offset:offset + 144].reshape(12, 12)
    selected_blocks = blocks[rng.choice(12, 8, replace=False)]
    countries = [c for c in OPTION_A_COUNTRIES if (pool.country == c).any()]
    treated = [c for c in countries if pool.loc[pool.country == c, "is_treated_country"].iloc[0]]
    controls = [c for c in countries if c not in treated]
    initial = [str(rng.choice(treated)), str(rng.choice(controls))]
    ordered = initial + list(rng.permutation([c for c in countries if c not in initial]))
    selected = ordered[:k]
    slots = np.resize(np.asarray(selected), 24).reshape(8, 3)
    parts = []
    for block, assigned in zip(selected_blocks, slots):
        assert len(set(assigned)) == 3
        parts.append(pool.loc[pool.week_index.isin(block) & pool.country.isin(assigned)])
    train = pd.concat(parts).sort_values(["country", "week_index"]).copy()
    assert len(train) == 288 and train.row_id.is_unique
    assert train.country.nunique() == k
    assert (train.groupby("week_index").size() == 3).all()
    assert (train.groupby("country", observed=True).size() == 288 // k).all()
    return train


def design(panel, stage, partitions, draws):
    if stage == "A":
        for country in OPTION_A_COUNTRIES:
            yield {"protocol": "leave_one_country_out", "fold": f"holdout_{country}", "draw": 0, "k": 11}, \
                panel.loc[panel.country != country].copy(), panel.loc[panel.country == country].copy()
        for name, split in partitions.items():
            yield {"protocol": "grouped_country", "fold": name, "draw": 0, "k": 8}, \
                panel.loc[panel.country.isin(split["train"])].copy(), panel.loc[panel.country.isin(split["test"])].copy()
    elif stage == "B":
        for group_number, (name, split) in enumerate(partitions.items()):
            pool = panel.loc[panel.country.isin(split["train"])].copy()
            test = panel.loc[panel.country.isin(split["test"])].copy()
            for draw in range(draws):
                for k in K_VALUES:
                    yield {"protocol": "fixed_size_diversity", "fold": name, "draw": draw, "k": k}, \
                        diversity_training(pool, k, draw, group_number), test
    elif stage == "C":
        test_start = int(np.sort(panel.week_index.unique())[-52])
        for name, split in partitions.items():
            train = panel.loc[panel.country.isin(split["train"]) & (panel.week_index + 13 < test_start)].copy()
            test = panel.loc[panel.country.isin(split["test"]) & (panel.week_index >= test_start)].copy()
            assert train.week_index.max() + 13 < test.week_index.min()
            yield {"protocol": "country_and_future", "fold": name, "draw": 0, "k": 8}, train, test
    else:
        raise ValueError(stage)


def cache_fit(cache, meta, train, test, method):
    name = "__".join(str(meta[x]) for x in ("protocol", "fold", "draw", "k")) + "__" + method
    path = cache / (name + ".json")
    signature = {"train_ids": train.row_id.astype(str).tolist(), "test_ids": test.row_id.astype(str).tolist(),
                 "features": FEATURES, "seed": SEED, "target": TARGET}
    if path.exists():
        result = json.loads(path.read_text())
        if result["signature"] != signature:
            raise ValueError(f"Cache signature mismatch: {path}")
        return result
    start = time.monotonic()
    dropped = [x for x in FEATURES if train[x].std(ddof=0) < 1e-12]
    active = [x for x in FEATURES if x not in dropped]
    pred, _, _, coefs, diag = evaluate_one(method, name, train, test, active, TARGET, SEED)
    pred["week_index"] = pred.row_id.map(test.set_index("row_id").week_index)
    assert pred.week_index.notna().all()
    raw = coefs.set_index("term").coefficient.to_dict()
    raw.update({x: 0.0 for x in dropped})
    np.testing.assert_allclose(raw["intercept"] + test[FEATURES].to_numpy(float) @ np.array([raw[x] for x in FEATURES]),
                               pred.y_pred, rtol=1e-8, atol=1e-5)
    result = {"signature": signature, "predictions": pred[["row_id", "country", "week_index", "fiscal_week", "y_true", "y_pred"]].to_dict("records"),
              "coefficients": raw, "diagnostics": diag, "constant_training_columns": dropped,
              "seconds": time.monotonic() - start}
    write_json(path, result)
    return result


def fingerprints():
    sources = [SAMPLE_TO_FILE["main"]]
    dictionary = RAW_DIR / "variable_dictionary.csv"
    if dictionary.exists():
        sources.append(dictionary)
    sources += [Path(__file__).parent / name for name in [
        "benchmark_predictive_robustness.py", "robustness_evaluation.py", "benchmark_environment_splits.py",
        "common.py", "coco_cmaes.py", "coco_core.py", "pooled_lasso.py", "anchor_regression.py", "mixed_effects.py"]]
    return {source_key(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}


def feature_dictionary(output):
    dictionary_path = RAW_DIR / "variable_dictionary.csv"
    if dictionary_path.exists():
        dictionary = pd.read_csv(dictionary_path)
        dictionary.to_csv(output / "source_variable_dictionary.csv", index=False)
    # Definitions are those already mapped from Adobe's dictionary in preparation.
    definitions = {
        "brand_media_hybrid_spend": "Brand-media channel or Demand Creation-labeled spend, without double counting",
        "dp_spend_funnel": "Spend labeled Demand Progression in Adobe's funnel classification",
        "dconv_spend_funnel": "Spend labeled Demand Conversion in Adobe's funnel classification",
        "acrobat_product_visits": "Product visit counts summed across reported product surfaces",
        "acrobat_product_orders": "Product order counts summed across reported product surfaces",
        "is_treated_country": "Country belongs to Adobe's designated Beacon rollout group",
        "post_treatment": "Week is at or after the country's official rollout; zero for controls",
    }
    rows = []
    for name in FEATURES:
        if "_lag" in name:
            base, lag = name.rsplit("_lag", 1)
            desc = definitions[base] + (" in the current week" if lag == "0" else f" {lag} weeks earlier")
        elif name.startswith("quarter_"):
            desc = "Fiscal quarter indicator for " + name.split("_")[1] + "; Q1 is reference"
        elif name.startswith("fiscal_year_"):
            desc = "Fiscal year indicator for " + name.split("_")[-1] + "; 2023 is reference"
        else:
            desc = definitions[name]
        rows.append({"feature": name, "description": desc})
    pd.DataFrame(rows).to_csv(output / "feature_dictionary.csv", index=False)


def summarize(stage_dir, pred, shifts, n_bootstrap):
    aggregate, country, draws, fold_summaries = [], [], [], []
    for (protocol, k), part in pred.groupby(["protocol", "k"], sort=False):
        stats, by_country, by_draw = summarize_uncertainty(part, n_bootstrap=n_bootstrap)
        aggregate.append(stats.assign(protocol=protocol, k=k))
        country.append(by_country.assign(protocol=protocol, k=k))
        draws.append(by_draw.assign(protocol=protocol, k=k))
        if part.fold.nunique() <= 3:
            for fold, subset in part.groupby("fold", sort=False):
                stat, _, _ = summarize_uncertainty(subset, n_bootstrap=n_bootstrap)
                fold_summaries.append(stat.assign(protocol=protocol, k=k, fold=fold))
    stats = pd.concat(aggregate, ignore_index=True)
    country = pd.concat(country, ignore_index=True)
    stats.to_csv(stage_dir / "metrics_ci.csv", index=False)
    country.to_csv(stage_dir / "country_metrics_ci.csv", index=False)
    pd.concat(draws, ignore_index=True).to_csv(stage_dir / "training_draw_metrics.csv", index=False)
    if fold_summaries:
        pd.concat(fold_summaries, ignore_index=True).to_csv(stage_dir / "fold_metrics_ci.csv", index=False)
    if stage_dir.name == "A":
        joined = country.merge(shifts.drop(columns=["draw", "fold"]), on=["protocol", "k", "country"], validate="many_to_one")
        joined.to_csv(stage_dir / "country_shift_rmse.csv", index=False)
        correlations = []
        for (protocol, method), part in joined.loc[joined.block_weeks == 13].groupby(["protocol", "method"]):
            correlations.append({"protocol": protocol, "method": method, "n_countries": len(part),
                                 "spearman_shift_rmse": spearmanr(part.shift_sw2, part.rmse).statistic})
        pd.DataFrame(correlations).to_csv(stage_dir / "shift_rmse_association.csv", index=False)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["A", "B", "C"], required=True)
    parser.add_argument("--draws", type=int, default=20)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--round", choices=["alpha", "beta"], default="beta")
    parser.add_argument("--partition-seed", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    args.output = args.output or OUTPUT / f"round_{args.round}"
    partition_seed = args.partition_seed if args.partition_seed is not None else {"alpha": 1234, "beta": 1235}[args.round]
    panel = load_option_a_panel("main")
    panel["country"] = panel.country.astype(str)
    assert panel.row_id.is_unique and not panel[FEATURES + [TARGET]].isna().any().any()
    partitions = country_partitions(panel, partition_seed)
    stage_dir = args.output / args.stage
    cache = stage_dir / "fits"
    cache.mkdir(parents=True, exist_ok=True)
    config = {"stage": args.stage, "round": f"round_{args.round}", "partition_seed": partition_seed,
              "target": TARGET, "features": FEATURES, "sample": "main", "seed": SEED,
              "methods": METHODS, "partitions": partitions, "n_draws": args.draws if args.stage == "B" else 1,
              "n_bootstrap": args.bootstrap, "block_lengths": [13, 26], "fingerprints": fingerprints(),
              "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
              "coco": {"risk_weight": 0.01, "iterations": 500, "sigma0": 0.02, "init": "erm"},
              "uncertainty": "Separate percentile intervals conditional on fitted models and observed countries; synchronized circular calendar blocks; no paired differences.",
              "feature_exclusion": "Two retrospective snapshot promotion columns excluded from all studies.",
              "diversity": "288 rows; 96 common calendar weeks; 3 countries per week; 8 x 12-week blocks; K=3,4,6,8.",
              "temporal": "Last 52 observation weeks test; every training origin + 13 precedes first test origin."}
    if (stage_dir / "config.json").exists():
        if json.loads((stage_dir / "config.json").read_text()) != config:
            if any(cache.glob("*.json")):
                raise ValueError("Configuration changed: use a new output directory")
            write_json(stage_dir / "config.json", config)
    else:
        write_json(stage_dir / "config.json", config)
    feature_dictionary(args.output)
    jobs = list(design(panel, args.stage, partitions, args.draws))
    pred_parts, audits, coef_rows, shift_rows, feature_shifts, memberships = [], [], [], [], [], []
    for number, (meta, train, test) in enumerate(jobs, 1):
        assert set(train.row_id).isdisjoint(test.row_id)
        assert set(train.country).isdisjoint(test.country)
        memberships.extend({**meta, "row_id": row, "role": "train"} for row in train.row_id)
        memberships.extend({**meta, "row_id": row, "role": "test"} for row in test.row_id)
        for country, part in test.groupby("country", sort=False):
            shift, details = predictor_shift(train, part, FEATURES)
            shift_rows.append({**meta, "country": country, **shift})
            feature_shifts.append(details.assign(**meta, country=country))
        for method in METHODS:
            result = cache_fit(cache, meta, train, test, method)
            pred = pd.DataFrame(result["predictions"]).assign(**meta, method=method)
            assert set(pred.row_id) == set(test.row_id)
            pred_parts.append(pred)
            coef_rows.extend({**meta, "method": method, "term": term, "coefficient": value}
                             for term, value in result["coefficients"].items())
            diag = result["diagnostics"]
            audits.append({**meta, "method": method, "n_train": len(train), "n_test": len(test),
                           "train_countries": " ".join(sorted(train.country.unique())),
                           "test_countries": " ".join(sorted(test.country.unique())),
                           "train_first_week": train.fiscal_week.min(), "train_last_week": train.fiscal_week.max(),
                           "train_last_origin_index": int(train.week_index.max()),
                           "test_first_week": test.fiscal_week.min(), "test_last_week": test.fiscal_week.max(),
                           "test_first_origin_index": int(test.week_index.min()),
                           "n_train_weeks": train.week_index.nunique(),
                           "constant_training_columns": " ".join(result["constant_training_columns"]),
                           "seconds": result["seconds"], "fit_method": diag.get("fit_method", method),
                           "converged": diag.get("converged", None),
                           "selected_alpha": diag.get("selected_alpha", None),
                           "selected_gamma": diag.get("selected_gamma", None)})
        print(f"{args.stage} [{number}/{len(jobs)}] {meta} train={len(train)} test={len(test)}", flush=True)
    predictions = pd.concat(pred_parts, ignore_index=True)
    shifts = pd.DataFrame(shift_rows)
    for name, frame in [("predictions", predictions), ("fit_audit", pd.DataFrame(audits)),
                        ("coefficients", pd.DataFrame(coef_rows)), ("distribution_shift", shifts),
                        ("feature_shift", pd.concat(feature_shifts, ignore_index=True)),
                        ("row_membership", pd.DataFrame(memberships))]:
        frame.to_csv(stage_dir / f"{name}.csv", index=False)
    stats = summarize(stage_dir, predictions, shifts, args.bootstrap)
    print(stats.loc[stats.block_weeks == 13, ["protocol", "k", "method", "metric", "estimate", "ci_low", "ci_high"]].to_string(index=False), flush=True)
    print(f"Saved {stage_dir}", flush=True)


if __name__ == "__main__":
    main()
