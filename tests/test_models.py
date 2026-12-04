"""Numerical and preprocessing checks using independent synthetic data only."""

import unittest

import numpy as np

from coco_core import build_environments, eq15_terms, eq15_terms_from_moments, environment_moments, fit_coco_cmaes
from common import fit_standardizer, inverse_target, raw_coefficients_from_standardized, transform_features
from benchmark_environment_splits import evaluate_one
from synthetic_demo import synthetic_panel


class ModelTests(unittest.TestCase):
    def test_raw_prediction_round_trip_and_training_only_scale(self):
        rng = np.random.default_rng(77)
        x, y = rng.normal(size=(40, 3)), rng.normal(size=40)
        test = rng.normal(size=(12, 3)) + 100
        bundle = fit_standardizer(x, y, standardize_y=True)
        coefficient, intercept = np.array([.2, -.4, .8]), .1
        raw_a, raw_b = raw_coefficients_from_standardized(coefficient, intercept, bundle)
        predicted = inverse_target(intercept + transform_features(test, bundle) @ coefficient, bundle)
        np.testing.assert_allclose(predicted, raw_a + test @ raw_b)
        np.testing.assert_allclose(bundle.x_mean, x.mean(axis=0))

    def test_coco_objective_and_seed(self):
        rng = np.random.default_rng(12)
        x = rng.normal(size=(60, 3))
        y = x @ np.array([.4, -.2, .1]) + rng.normal(size=60)
        envs = build_environments(x, y, np.repeat(["a", "b", "c"], 20))
        alpha = np.array([.1, -.3, .2])
        kwargs = dict(lambda_r=.01, eq20_weight=0., known_exogenous_idx=[2], use_known_exogenous=True)
        direct = eq15_terms(envs, alpha, **kwargs)
        moment = eq15_terms_from_moments(environment_moments(envs), alpha, **kwargs)
        np.testing.assert_allclose(direct, moment, atol=1e-12)
        fits = [fit_coco_cmaes(envs, **kwargs, seed=1234, init="erm", sigma0=.02,
                               maxiter=10, popsize=None) for _ in range(2)]
        np.testing.assert_array_equal(fits[0].alpha, fits[1].alpha)
        self.assertTrue(np.isfinite(fits[0].objective))

    def test_each_method_reconstructs_predictions(self):
        panel = synthetic_panel()
        train = panel.loc[panel.country.isin(["US", "DE", "BR"])]
        test = panel.loc[panel.country.eq("JP")]
        features = ["dconv_spend_funnel_lag0", "acrobat_product_orders", "quarter_Q2"]
        for method in ["pooled_ols", "pooled_lasso", "mixed_effects", "anchor_regression", "coco_cmaes"]:
            with self.subTest(method=method):
                pred, _, metrics, coefs, _ = evaluate_one(
                    method, "synthetic", train, test, features, "future_13w_twp_geomean", 1234)
                raw = coefs.set_index("term").coefficient
                expected = raw["intercept"] + test[features].to_numpy() @ raw.loc[features].to_numpy()
                np.testing.assert_allclose(pred.y_pred, expected)
                self.assertTrue(np.isfinite(metrics["rmse"]))


if __name__ == "__main__":
    unittest.main()
