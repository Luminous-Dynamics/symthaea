# SPDX-License-Identifier: AGPL-3.0-or-later
import unittest
import numpy as np
import direct_interval_mc as reference
import direct_interval_mc_1d_fast as fast

class FastNullCoordinateTests(unittest.TestCase):
    def test_matches_cartesian_oracle_on_seeded_poisson_samples(self):
        for seed in range(100):
            t, x, _ = fast.sample_future_cone_1d(np.random.default_rng(seed), 100.0, 1.0)
            np.testing.assert_array_equal(
                fast.root_link_mask_null_fast(t, x),
                reference.root_link_mask(t, x.reshape(-1, 1)),
            )

    def test_lorentz_boost_invariant(self):
        t, x, _ = fast.sample_future_cone_1d(np.random.default_rng(77), 100.0, 1.0)
        original = fast.root_link_mask_null_fast(t, x)
        for eta in (0.1, 0.5, 1.0, 2.0, 4.0):
            c, s = np.cosh(eta), np.sinh(eta)
            boosted_t = c * t - s * x
            boosted_x = c * x - s * t
            np.testing.assert_array_equal(fast.root_link_mask_null_fast(boosted_t, boosted_x), original)

    def test_strict_u_tie_groups_do_not_see_each_other(self):
        t = np.array([2.0, 2.0, 3.0])
        x = np.array([0.0, 1.0, 0.0])
        result = fast.root_link_mask_null_fast(t, x)
        expected = reference.root_link_mask(t, x.reshape(-1, 1))
        np.testing.assert_array_equal(result, expected)

    def test_empty_and_shape_validation(self):
        self.assertEqual(fast.root_link_mask_null_fast(np.empty(0), np.empty(0)).size, 0)
        with self.assertRaises(ValueError):
            fast.root_link_mask_null_fast(np.array([1]), np.array([1, 2]))

    def test_run_receipt_is_reproducible(self):
        a = fast.run(100.0, 1.0, 5, 123, 100)
        b = fast.run(100.0, 1.0, 5, 123, 100)
        self.assertEqual(a["root_links_total"], b["root_links_total"])
        self.assertEqual(a["observed_link_weighted_mean_hat_tau"], b["observed_link_weighted_mean_hat_tau"])

if __name__ == "__main__":
    unittest.main()
