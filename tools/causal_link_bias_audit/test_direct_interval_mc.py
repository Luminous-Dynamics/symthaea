# SPDX-License-Identifier: AGPL-3.0-or-later
import unittest

import numpy as np

import direct_interval_mc as mc


class DirectIntervalMonteCarloTests(unittest.TestCase):
    def test_cone_samples_are_inside_future_cone(self):
        rng = np.random.default_rng(17)
        for d in (1, 2, 3):
            t, x, tau = mc.sample_cone(rng, d, 100.0, 1.0)
            self.assertEqual(x.shape[1], d)
            self.assertTrue(np.all(t > 0.0))
            self.assertTrue(np.all(t < 1.0))
            self.assertTrue(np.all(np.linalg.norm(x, axis=1) < t))
            self.assertTrue(np.all(tau >= 0.0))

    def test_direct_interval_fixture_has_expected_link_mask(self):
        t = np.array([1.0, 0.5])
        x = np.array([[0.0], [0.0]])
        mask = mc.root_link_mask(t, x)
        np.testing.assert_array_equal(mask, np.array([False, True]))

    def test_null_coordinate_oracle_matches_minkowski_predicate(self):
        for seed in range(50):
            rng = np.random.default_rng(seed)
            t, x, _ = mc.sample_cone(rng, 1, 80.0, 2.0)
            cart = mc.root_link_mask(t, x)
            null = mc.root_link_mask_null_1d(t, x)
            np.testing.assert_array_equal(cart, null)

    def test_root_link_mask_is_lorentz_boost_invariant(self):
        # The finite set need not remain inside the original coordinate-time
        # truncation after a boost; causal precedence and link membership must.
        for d in (1, 2, 3):
            rng = np.random.default_rng(17000 + d)
            t, x, _ = mc.sample_cone(rng, d, 100.0, 1.0)
            expected = mc.root_link_mask(t, x)
            for rapidity in (0.5, 1.0, 2.0, 4.0):
                c, s = np.cosh(rapidity), np.sinh(rapidity)
                boosted_t = c * t - s * x[:, 0]
                boosted_x = x.copy()
                boosted_x[:, 0] = c * x[:, 0] - s * t
                actual = mc.root_link_mask(boosted_t, boosted_x)
                np.testing.assert_array_equal(actual, expected)

    def test_empty_sprinkling_has_no_links(self):
        mask = mc.root_link_mask(np.empty((0,)), np.empty((0, 2)))
        self.assertEqual(mask.size, 0)

    def test_deterministic_seed_reproduces_points(self):
        t1, x1, tau1 = mc.sample_cone(np.random.default_rng(2026), 2, 50.0, 1.0)
        t2, x2, tau2 = mc.sample_cone(np.random.default_rng(2026), 2, 50.0, 1.0)
        np.testing.assert_array_equal(t1, t2)
        np.testing.assert_array_equal(x1, x2)
        np.testing.assert_array_equal(tau1, tau2)

    def test_small_direct_mc_is_reproducible(self):
        a = mc.run(100.0, 1.0, 4, 123)
        b = mc.run(100.0, 1.0, 4, 123)
        for ra, rb in zip(a["results"], b["results"]):
            self.assertEqual(ra["total_observed_links"], rb["total_observed_links"])
            self.assertAlmostEqual(
                ra["observed_root_link_mean"], rb["observed_root_link_mean"]
            )

    def test_rejects_invalid_run_parameters(self):
        for args in [(0.0, 1.0, 1, 1), (1.0, 0.0, 1, 1), (1.0, 1.0, 0, 1)]:
            with self.assertRaises(ValueError):
                mc.run(*args)


if __name__ == "__main__":
    unittest.main()
