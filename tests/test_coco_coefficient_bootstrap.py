"""Tests for the coefficient-bootstrap sampling and eligibility rules."""

import unittest

import numpy as np

from bootstrap_coco_coefficients import estimable_slopes, excludes_zero, sampled_calendar


class CoefficientBootstrapTests(unittest.TestCase):
    def test_reproducible_consecutive_calendar_blocks(self):
        indices = sampled_calendar(151, 13, 7)
        np.testing.assert_array_equal(indices, sampled_calendar(151, 13, 7))
        self.assertEqual(len(indices), 151)
        for start in range(0, 151, 13):
            self.assertTrue(np.all(np.diff(indices[start:start + 13]) % 151 == 1))
        self.assertFalse(np.array_equal(indices, sampled_calendar(151, 13, 8)))

    def test_same_draw_preserves_country_synchronization(self):
        weeks = sampled_calendar(151, 26, 2)
        observed = np.stack([np.arange(151)[weeks] for _ in range(6)])
        self.assertEqual(observed.size, 906)
        np.testing.assert_array_equal(observed, np.broadcast_to(weeks, (6, 151)))

    def test_duplicate_and_constant_slopes_are_not_identified(self):
        rng = np.random.default_rng(12)
        x = rng.normal(size=(100, 2))
        augmented = np.column_stack([x, x[:, 0], np.ones(100)])
        identified, rank = estimable_slopes(augmented)
        self.assertEqual(rank, 2)
        np.testing.assert_array_equal(identified, [False, True, False, False])

    def test_missing_reference_category_is_detected(self):
        category = np.arange(90) % 3
        x = np.column_stack([category == j for j in range(3)]).astype(float)
        identified, rank = estimable_slopes(x)
        self.assertEqual(rank, 2)
        self.assertFalse(identified.any())

    def test_zero_boundary_and_invalid_intervals_are_not_marked(self):
        self.assertTrue(excludes_zero(0.1, 0.3))
        self.assertTrue(excludes_zero(-0.3, -0.1))
        for interval in [(0, 1), (-1, 0), (-1, 1), (np.nan, 1)]:
            self.assertFalse(excludes_zero(*interval))


if __name__ == "__main__":
    unittest.main()
