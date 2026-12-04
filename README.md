# Adobe: Causal-Oriented Prediction

Research code for seeking predictive relationships that transfer across country
environments. **Causal-oriented prediction** uses causal-invariance ideas to guide
prediction under distribution shift (changes between training and deployment
populations). **CoCo-CMA-ES** is the realization evaluated here, not the definition
of the broader approach.

**This repository contains no Adobe data, data dictionaries, fitted models,
empirical results, or internal reports.** The original inputs are restricted and
must be obtained through an authorized arrangement. The synthetic example is
generated independently and cannot reproduce the empirical findings. This is
research code, not an Adobe product or a claim of Adobe endorsement.

## What Is Included

The retained methods are pooled OLS (ordinary least squares), pooled lasso
(absolute-coefficient-penalized regression), mixed-effects regression (shared
slopes and random country intercepts), anchor regression (a country-anchored
robustness penalty), and CoCo-CMA-ES (our stability-seeking implementation).
Anchor regression is also causally motivated; this is not a comparison of all
causal-oriented methods against exclusively noncausal methods.

| Component | Entry point |
|---|---|
| Data preparation from the authorized country-week panel | `code/build_option_a_data.py` |
| Country transfer, fixed-size diversity, country/time transfer, and leave-one-country-out evaluation | `code/benchmark_predictive_robustness.py` |
| RMSE tables and PNG figures from saved metrics | `code/plot_predictive_robustness.py` |
| Country-specific OLS coefficient map | `code/country_ols_embedding.py` |
| Retained six-country coefficient fits | `code/benchmark_beacon_predictors.py` |
| Grouped coefficient bars and magnitude ranking | `code/plot_beacon_coefficient_bars.py` |
| Full-refit coefficient block bootstrap | `code/bootstrap_coco_coefficients.py` |

Each baseline has its own module. `common.py`, `coco_core.py`,
`benchmark_environment_splits.py`, and `robustness_evaluation.py` provide shared
scaling, optimization, fitting, and uncertainty calculations. Exploratory model
searches and the basinhopping optimizer are deliberately omitted.

## Install and Test Without Adobe Data

Use Python 3.10 or 3.11. The direct dependencies are pinned to the versions used
for local verification. Different numerical libraries or hardware can still
change a nonconvex fit or a t-SNE embedding (a nonlinear similarity map).
The two promotion-snapshot columns in the coefficient illustration are identical;
their individual coefficients can also vary numerically without changing fitted
predictions. Compare predictions and estimable coefficient combinations, rather
than requiring separate duplicate-column weights to match bit for bit.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
PYTHONPATH=code python -m unittest discover -s tests -v
python code/synthetic_demo.py --fit
```

The demo writes only newly generated toy observations to the ignored `data/`
directory and toy metrics to the ignored `results/` directory. It refuses to
overwrite an existing panel. It exercises the five-method fitting backend, but
does not establish empirical accuracy or causal identification. The tests cover
training-only scaling, prediction reconstruction, optimizer reproducibility,
country separation, temporal purging, fixed-size diversity sampling, synchronized
block resampling, and coefficient estimability.

## Private Inputs

All paths are configurable; no machine-specific paths are embedded in the code.
Set these variables **before** invoking Python:

```bash
export ADOBE_RAW_DIR=/secure/path/to/authorized/package
export ADOBE_DATA_DIR=/secure/path/to/prepared/panel
export ADOBE_RESULTS_DIR=/secure/path/to/new/reproduction
```

Defaults are `private_inputs/`, `data/`, and `results/` under this repository,
respectively. All are ignored by Git. Never force-add private inputs or generated
outputs. Use a different directory for real data than for the synthetic example.

`ADOBE_RAW_DIR/country_week_panel.csv` is the already consolidated country-week
panel from the revised research package, not a directory of unrelated raw event
tables. The optional `variable_dictionary.csv` remains private and is copied only
to local analysis outputs. No download service or access credentials are provided.
With authorized inputs, prepare the panel using:

```bash
python code/build_option_a_data.py
```

Alternatively, point `ADOBE_DATA_DIR` at existing prepared files. The main runner
reads `panel_option_a_l4_main.csv`; the optional strict sample uses
`panel_option_a_l4_strict.csv`. The preparation script creates four weekly lags,
calendar indicators, sample flags, and local variable-definition files. It expects
the supplied panel to contain the precomputed forward outcomes and source flags;
it does not reconstruct subscription records from daily logs.

### Analysis Schema

An observation is a country-week and an environment is a country. The retained
design uses 12 countries and 151 consecutive forecast origins per country. The
fixed-size diversity sampler requires at least 144 available weeks. This is a
study-specific reproduction pipeline, not an arbitrary-panel forecasting API.

| Field or block | Meaning |
|---|---|
| `row_id`, `country`, `week_index`, `fiscal_week` | Unique observation ID, country environment, ordered week index, and fiscal-week label |
| `future_13w_twp_geomean` | Future 13-week geometric mean of trial-to-paid subscriptions, modeled in levels |
| `future_13w_conversions_geomean` | Secondary future-subscription outcome, retained in the original sample-availability rule |
| `brand_media_hybrid_spend_lag0` through `lag4` | Current and four preceding weeks of brand/creation spending |
| `dp_spend_funnel_lag0` through `lag4` | Current and four preceding weeks of Demand Progression spending |
| `dconv_spend_funnel_lag0` through `lag4` | Current and four preceding weeks of Demand Conversion spending |
| `acrobat_product_visits`, `acrobat_product_orders` | Current product visits and product-tracking orders |
| `quarter_Q2` through `quarter_Q4`, `fiscal_year_2024` through `fiscal_year_2026` | Fiscal-quarter and fiscal-year indicators, relative to Q1 and 2023 |
| `is_treated_country`, `post_treatment` | Beacon rollout-group membership and whether the official rollout has been reached; not estimated treatment effects |
| `snapshot_promo_availability_window_count`, `snapshot_active_status_promo_window_count` | Retrospective promotion-snapshot measures; excluded from main prediction benchmarks |

Additional metadata used by preparation and diagnostic scripts include `role`,
`role_group`, `fiscal_quarter`, `quarter_of_year`, `treatment_start`, source spending
series, and source quality flags. Exact required preparation fields appear in
`build_option_a_data.py`; the authorized dictionary is the authoritative source.
There is no missing-value imputation in the retained main comparison.

The main benchmark has **25 predictors**, excluding the two promotion snapshots
and including the two rollout indicators. The coefficient illustration uses an
earlier **27-predictor** specification. The country-specific OLS map uses **19
common predictors**. These are distinct fits, not interchangeable explanations
of one model. Standalone baseline CLIs retain the historical feature block;
use the benchmark runner for the report's main 25-predictor comparison.

## Reproduce the Retained Evaluations

After configuring authorized private paths:

```bash
python code/benchmark_predictive_robustness.py --round beta --stage A
python code/benchmark_predictive_robustness.py --round beta --stage B
python code/benchmark_predictive_robustness.py --round beta --stage C
python code/plot_predictive_robustness.py --root "$ADOBE_RESULTS_DIR/predictive_robustness/round_beta"
```

- **A: Unseen countries.** Three eight-country/four-country partitions plus the
  exhaustive leave-one-country-out comparison. Presentation tables show overall
  and worst observed country RMSE (root mean squared error), without intervals.
- **B: Training-country diversity.** Compare three, four, six, and eight countries
  with exactly 288 training rows, 96 matched calendar weeks, and 20 training draws.
  The presentation figure displays CoCo-CMA-ES only; numerical outputs retain all
  methods. Keeping total rows fixed does not hold observations per country fixed.
- **C: Country and time.** Train on early origins and evaluate unseen countries in
  the final 52 origins. The 13-week outcome-window purge prevents training labels
  from reaching the test period; it is not a historical data-release audit.

Use `--round alpha` for the alternative partition. These names describe partitions
of the same data, not independent study waves. Leave-one-country-out results are
shared across rounds and must not be counted twice. Defaults are 20 diversity
draws and 2,000 bootstrap replicates. Smaller `--draws` or `--bootstrap` values are
for software smoke tests only, not a reproduction of reported uncertainty.

Each stage saves predictions, row memberships, coefficients, fit diagnostics,
source checksums, and separate uncertainty summaries. Cached fits are reused only
under the same configuration. If code, inputs, or settings change, choose a fresh
output directory; do not overwrite the private reference archive.

## Coefficient Analyses

```bash
python code/country_ols_embedding.py
python code/benchmark_beacon_predictors.py
python code/plot_beacon_coefficient_bars.py
python code/bootstrap_coco_coefficients.py --n-bootstrap 2000 --workers 4
```

The coefficient illustration trains on US, DE, BR, CA, MX, and ES, with seed 1234.
The plotting script reconstructs saved predictions and expresses slopes on one
training-sample standard-deviation scale. It produces a two-panel portrait PNG,
a coefficient CSV, a top-five CSV, and a short Markdown interpretation guide.
Coefficient intervals use 2,000 full refits at each of the 13- and 26-week block
lengths. This is substantially more expensive than the prediction-error bootstrap.

## Method and Interpretation

For each country, CoCo forms a half-mean-squared prediction loss and its coefficient
derivative. The implemented criterion averages the **smoothed Euclidean norm** of
the elementwise coefficient/derivative product, plus `0.01` times prediction risk.
The six predetermined calendar coordinates use weight one instead of their fitted
coefficient in that product. This is not a squared-norm penalty. Both predictors
and outcome are standardized using pooled training rows only; the standardized
CoCo intercept is fixed at zero.

CMA-ES (covariance matrix adaptation evolution strategy) starts at pooled OLS,
uses seed 1234, initial scale `0.02`, at most 500 generations, and population size
`4 + floor(3 log p)`. The best candidate includes the initialization. Derivatives
define the criterion; optimizer updates do not use stochastic gradient descent.
No global-optimality or optimizer-superiority guarantee is claimed.

Lasso and anchor penalties use country-holdout validation within training data.
All methods see the same rows and candidate predictors in each benchmark fit.
Training-constant features are removed and receive zero reconstructed slopes.
For unseen countries, mixed-effects predictions omit unobserved country offsets.

Prediction-error intervals use synchronized circular calendar-block resampling
(consecutive weeks sampled jointly across countries), with no model refits and
no paired method-difference intervals. They condition on the fitted models and
observed countries. Coefficient intervals instead refit the model and training
scales, then transform slopes back to a fixed reference scale. Neither procedure
supplies a guarantee over all future markets.

Coefficients are **candidate stable predictive associations**, not confirmed
invariant relationships, causal advertising returns, evidence of an exact
four-week response delay, or spending recommendations. Downweighting relative to
OLS is reduced predictive reliance, not proof that a variable is unstable.
Findings are exploratory and split-dependent; this code does not remove earlier
specification selection or create an untouched confirmatory dataset.

## Reference and Data Rights

Mingzhang Yin, Yixin Wang, and David M. Blei (2024). *Optimization-based Causal
Estimation from Heterogeneous Environments*. Journal of Machine Learning Research,
25, 1-44. [Paper](https://jmlr.org/papers/v25/21-1028.html).

Repository publication does not confer rights to Adobe's datasets or internal
materials. No dataset redistribution license is supplied. This repository has no
separate software license at present; contact the author about reuse permissions.
