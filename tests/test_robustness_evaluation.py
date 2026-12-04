"""Small numerical and leakage-guard tests, independent of benchmark outcomes."""

import unittest
import numpy as np
import pandas as pd

from synthetic_demo import synthetic_panel
from benchmark_predictive_robustness import country_partitions, design, diversity_training
from robustness_evaluation import circular_block_weights, predictor_shift, summarize_uncertainty


class RobustnessTests(unittest.TestCase):
    def test_beta_partitions_are_new_and_calendar_sampling_is_unchanged(self):
        panel = synthetic_panel()
        panel["country"] = panel.country.astype(str)
        alpha = country_partitions(panel, 1234)
        beta = country_partitions(panel, 1235)
        self.assertTrue({frozenset(x["test"]) for x in alpha.values()}.isdisjoint(
            {frozenset(x["test"]) for x in beta.values()}))
        for i, name in enumerate(alpha):
            calendars = []
            for splits in [alpha, beta]:
                pool = panel.loc[panel.country.isin(splits[name]["train"])]
                for k in (3, 4, 6, 8):
                    train = diversity_training(pool, k, 0, i)
                    self.assertEqual(train.is_treated_country.nunique(), 2)
                    calendars.append(train.groupby("week_index").size())
            for calendar in calendars[1:]:
                pd.testing.assert_series_equal(calendar, calendars[0])

    def test_shift_identity_translation_and_y_independence(self):
        x = pd.DataFrame({"x": np.arange(60, dtype=float), "duplicate": np.arange(60, dtype=float), "constant": 1})
        same, _ = predictor_shift(x, x, list(x))
        self.assertEqual(same["shift_sw2"], 0)
        shifted = x.copy()
        shifted["x"] += 2 * x.x.std(ddof=0)
        metric, _ = predictor_shift(x, shifted, list(x))
        self.assertAlmostEqual(metric["shift_sw2"], 2)
        self.assertEqual(metric["shift_dimension"], 1)

    def test_bootstrap_constant_errors_and_worst_country(self):
        rows = [{"method": "test", "draw": d, "country": c, "week_index": t,
                 "y_true": 0., "y_pred": value}
                for d in range(2) for c, value in [("A", 1.), ("B", 3.)] for t in range(52)]
        stats, _, _ = summarize_uncertainty(pd.DataFrame(rows), n_bootstrap=100)
        for row in stats.itertuples():
            expected = np.sqrt(5) if row.metric == "overall_rmse" else 3.
            self.assertAlmostEqual(row.estimate, expected)
            self.assertAlmostEqual(row.ci_low, expected)
            self.assertAlmostEqual(row.ci_high, expected)
        weights = circular_block_weights(52, 13, 100, 12)
        np.testing.assert_allclose(weights.sum(axis=1), 1)

    def test_bootstrap_matches_direct_resampling(self):
        rows = [{"method": "test", "draw": d, "country": c, "week_index": t,
                 "y_true": 0., "y_pred": (t + 1) * value + d}
                for d in range(2) for c, value in [("A", 1.), ("B", 1.7)] for t in range(52)]
        frame = pd.DataFrame(rows)
        stats, _, _ = summarize_uncertainty(frame, n_bootstrap=100)
        for length in (13, 26):
            rng = np.random.default_rng(1234 + length)
            starts = rng.integers(0, 52, size=(100, int(np.ceil(52 / length))))
            overall, worst = [], []
            for start_row in starts:
                indices = np.concatenate([(s + np.arange(length)) % 52 for s in start_row])[:52]
                draw_overall, draw_worst = [], []
                for d in range(2):
                    matrix = frame.loc[frame.draw == d].pivot(index="week_index", columns="country", values="y_pred").to_numpy()
                    err = matrix[indices] ** 2
                    draw_overall.append(np.sqrt(err.mean()))
                    draw_worst.append(np.sqrt(err.mean(axis=0)).max())
                overall.append(np.mean(draw_overall))
                worst.append(np.mean(draw_worst))
            for metric, values in [("overall_rmse", overall), ("worst_country_rmse", worst)]:
                row = stats.loc[(stats.metric == metric) & (stats.block_weeks == length)].iloc[0]
                np.testing.assert_allclose([row.ci_low, row.ci_high], np.quantile(values, [0.025, 0.975]))

    def test_diversity_and_time_design(self):
        panel = synthetic_panel()
        panel["country"] = panel.country.astype(str)
        splits = country_partitions(panel)
        for number, split in enumerate(splits.values()):
            pool = panel.loc[panel.country.isin(split["train"])]
            for draw in range(3):
                calendars = []
                for k in (3, 4, 6, 8):
                    train = diversity_training(pool, k, draw, number)
                    self.assertEqual(len(train), 288)
                    self.assertEqual(train.country.nunique(), k)
                    self.assertEqual(train.is_treated_country.nunique(), 2)
                    calendars.append(train.groupby("week_index").size())
                for calendar in calendars[1:]:
                    pd.testing.assert_series_equal(calendar, calendars[0])
        for _, train, test in design(panel, "C", splits, 20):
            self.assertLess(train.week_index.max() + 13, test.week_index.min())
            self.assertEqual(test.week_index.nunique(), 52)
            self.assertFalse(set(train.country) & set(test.country))


if __name__ == "__main__":
    unittest.main()
