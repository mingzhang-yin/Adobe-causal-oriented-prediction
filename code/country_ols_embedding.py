#!/usr/bin/env python3

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from common import OPTION_A_COUNTRIES, RESULTS_DIR, TARGET_CHOICES, get_feature_columns, load_option_a_panel


REDUNDANT_PROMO = "snapshot_active_status_promo_window_count"
BRAND_PREFIX = "brand_media_hybrid_spend_lag"
COLORS = {"treated": "#C2633B", "control": "#117E75"}


def fit_country_ols(frame: pd.DataFrame, features: list[str], target: str) -> dict:
    X = frame[features].to_numpy(dtype=float)
    y = frame[target].to_numpy(dtype=float)
    x_mean = X.mean(axis=0)
    x_sd = X.std(axis=0, ddof=0)
    y_mean = float(y.mean())
    y_sd = float(y.std(ddof=0))
    if y_sd < 1e-12:
        raise ValueError("Outcome has no within-country variation")

    usable = [index for index, sd in enumerate(x_sd) if sd > 1e-12]
    Xz = (X[:, usable] - x_mean[usable]) / x_sd[usable]
    yz = (y - y_mean) / y_sd
    X_aug = np.column_stack([np.ones(len(frame)), Xz])
    beta_scaled, _, rank, _ = np.linalg.lstsq(X_aug, yz, rcond=None)
    if rank != X_aug.shape[1]:
        raise ValueError(f"OLS design is rank deficient: rank={rank}, columns={X_aug.shape[1]}")

    coef_raw = pd.Series(np.nan, index=features, dtype=float)
    coef_std = pd.Series(np.nan, index=features, dtype=float)
    coef_raw.iloc[usable] = beta_scaled[1:] * y_sd / x_sd[usable]
    coef_std.iloc[usable] = beta_scaled[1:]
    intercept_raw = y_mean - float(np.dot(x_mean[usable], coef_raw.iloc[usable]))
    fitted_scaled = X_aug @ beta_scaled
    fitted_raw = y_mean + y_sd * fitted_scaled
    np.testing.assert_allclose(fitted_raw, intercept_raw + X[:, usable] @ coef_raw.iloc[usable], rtol=0, atol=1e-7)
    r2 = 1.0 - float(np.sum((y - fitted_raw) ** 2) / np.sum((y - y_mean) ** 2))
    singular_values = np.linalg.svd(Xz, compute_uv=False)

    return {
        "intercept_raw": intercept_raw,
        "coef_raw": coef_raw,
        "coef_std": coef_std,
        "r2_in_sample": r2,
        "rank": int(rank),
        "n_predictors": len(usable),
        "condition_number": float(singular_values[0] / singular_values[-1]),
    }


def country_coefficient_rows(country: str, features: list[str], fit: dict, excluded: set[str] | None = None) -> list[dict]:
    excluded = set() if excluded is None else excluded
    rows = [{"country": country, "term": "intercept", "raw_coefficient": fit["intercept_raw"], "standardized_coefficient": np.nan, "status": "estimated"}]
    for term in features:
        raw_value = fit["coef_raw"].get(term, np.nan)
        std_value = fit["coef_std"].get(term, np.nan)
        status = "redundant" if term in excluded else "constant" if pd.isna(raw_value) else "estimated"
        rows.append({
            "country": country,
            "term": term,
            "raw_coefficient": raw_value,
            "standardized_coefficient": std_value,
            "status": status,
        })
    return rows


def embed_coefficients(common_coefs: pd.DataFrame, common_features: list[str], seed: int) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    matrix = common_coefs.pivot(index="country", columns="term", values="standardized_coefficient").loc[OPTION_A_COUNTRIES, common_features]
    assert matrix.notna().all().all()
    X = matrix.to_numpy(dtype=float)
    pca = PCA(n_components=2)
    pca_xy = pca.fit_transform(X)
    tsne_xy = TSNE(n_components=2, perplexity=3, init="pca", learning_rate="auto", random_state=seed).fit_transform(X)
    embedding = pd.DataFrame({
        "country": OPTION_A_COUNTRIES,
        "pca_1": pca_xy[:, 0],
        "pca_2": pca_xy[:, 1],
        "tsne_1": tsne_xy[:, 0],
        "tsne_2": tsne_xy[:, 1],
    })
    loadings = pd.DataFrame({"term": common_features, "pca_1_loading": pca.components_[0], "pca_2_loading": pca.components_[1]})
    return embedding, pca.explained_variance_ratio_, loadings


def draw_tsne_only(embedding: pd.DataFrame, output_dir) -> None:
    """Render saved coordinates without refitting OLS or recomputing t-SNE."""
    if not embedding.country.is_unique or set(embedding.country) != set(OPTION_A_COUNTRIES):
        raise ValueError("Expected one saved embedding row per country")
    if not np.isfinite(embedding[["tsne_1", "tsne_2"]].to_numpy(float)).all():
        raise ValueError("Saved t-SNE coordinates are not finite")
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 11})
    fig, ax = plt.subplots(figsize=(8.6, 7.6), facecolor="#FAF9F5")
    ax.set_facecolor("#FAF9F5")
    ax.set_title("Country-specific OLS Coef in two dimensions", fontsize=17,
                 fontweight="bold", pad=20)
    for row in embedding.itertuples():
        ax.scatter(row.tsne_1, row.tsne_2, s=90, color=COLORS[row.role_group],
                   edgecolors="white", linewidths=1.2, zorder=3)
        ax.annotate(row.country,
                    (row.tsne_1, row.tsne_2), xytext=(6, 6), textcoords="offset points",
                    fontsize=10, fontweight="bold", color="#253335", zorder=4)
    x_range = float(embedding.tsne_1.max() - embedding.tsne_1.min())
    y_range = float(embedding.tsne_2.max() - embedding.tsne_2.min())
    ax.set_xlim(embedding.tsne_1.min() - 0.13 * x_range,
                embedding.tsne_1.max() + 0.18 * x_range)
    ax.set_ylim(embedding.tsne_2.min() - 0.18 * y_range,
                embedding.tsne_2.max() + 0.18 * y_range)
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.grid(color="#DDE2DD", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    handles = [plt.Line2D([0], [0], marker="o", linestyle="", markersize=9,
                          color=COLORS[group], label=label)
               for group, label in [("treated", "Beacon-treated (campaign rollout)"),
                                    ("control", "Control countries")]]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.065),
               ncol=2, frameon=False, fontsize=10)
    fig.subplots_adjust(left=0.11, right=0.97, bottom=0.20, top=0.90)
    path = output_dir / "country_ols_coefficients_tsne.png"
    fig.savefig(path, dpi=300, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit within-country OLS models and embed comparable slope vectors in 2D.")
    parser.add_argument("--sample", choices=["main", "strict"], default="main")
    parser.add_argument("--target", choices=TARGET_CHOICES, default="future_13w_twp_geomean")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--tsne-only", action="store_true",
                        help="Create a t-SNE-only PNG from saved coordinates; do not refit")
    args = parser.parse_args()

    if args.tsne_only:
        output_dir = RESULTS_DIR / "country_ols" / f"{args.sample}__{args.target}"
        embedding = pd.read_csv(output_dir / "country_ols_embedding.csv")
        draw_tsne_only(embedding, output_dir)
        return

    panel = load_option_a_panel(args.sample)
    features = get_feature_columns()
    if not (panel["snapshot_promo_availability_window_count"] == panel[REDUNDANT_PROMO]).all():
        raise ValueError("Promotion columns are not identical; revisit the redundant-column rule")
    full_features = [term for term in features if term != REDUNDANT_PROMO]
    common_features = [term for term in full_features if not term.startswith(BRAND_PREFIX)]
    full_rows = []
    common_rows = []
    diagnostics = []

    for country in OPTION_A_COUNTRIES:
        frame = panel.loc[panel["country"].astype(str) == country]
        full_fit = fit_country_ols(frame, full_features, args.target)
        common_fit = fit_country_ols(frame, common_features, args.target)
        full_rows.extend(country_coefficient_rows(country, features, full_fit, {REDUNDANT_PROMO}))
        common_rows.extend(country_coefficient_rows(country, common_features, common_fit))
        diagnostics.append({
            "country": country,
            "role_group": str(frame["role_group"].iloc[0]),
            "n_rows": len(frame),
            "full_n_predictors": full_fit["n_predictors"],
            "full_rank_with_intercept": full_fit["rank"],
            "full_condition_number": full_fit["condition_number"],
            "full_r2_in_sample": full_fit["r2_in_sample"],
            "common_n_predictors": common_fit["n_predictors"],
            "common_rank_with_intercept": common_fit["rank"],
            "common_condition_number": common_fit["condition_number"],
            "common_r2_in_sample": common_fit["r2_in_sample"],
            "brand_nonzero_weeks": int((frame["brand_media_hybrid_spend_lag0"] != 0).sum()),
        })

    full_coefs = pd.DataFrame(full_rows)
    common_coefs = pd.DataFrame(common_rows)
    diagnostic_table = pd.DataFrame(diagnostics)
    embedding, explained, loadings = embed_coefficients(common_coefs, common_features, args.seed)
    embedding = embedding.merge(diagnostic_table[["country", "role_group"]], on="country", validate="one_to_one")

    output_dir = RESULTS_DIR / "country_ols" / f"{args.sample}__{args.target}"
    output_dir.mkdir(parents=True, exist_ok=True)
    full_coefs.to_csv(output_dir / "country_ols_full_coefficients.csv", index=False)
    common_coefs.to_csv(output_dir / "country_ols_common_coefficients.csv", index=False)
    diagnostic_table.to_csv(output_dir / "country_ols_diagnostics.csv", index=False)
    embedding.to_csv(output_dir / "country_ols_embedding.csv", index=False)
    loadings.to_csv(output_dir / "country_ols_pca_loadings.csv", index=False)
    draw_tsne_only(embedding, output_dir)
    print(f"Saved country OLS coefficients and 2D plot to {output_dir}")
    print(f"PCA variance explained: PC1={explained[0]:.3f}, PC2={explained[1]:.3f}, total={sum(explained):.3f}")
    print(diagnostic_table[["country", "full_n_predictors", "common_r2_in_sample", "brand_nonzero_weeks"]].to_string(index=False))


if __name__ == "__main__":
    main()
