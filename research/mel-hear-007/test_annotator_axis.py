import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import simulate_annotator_axis as sim


class AnnotatorAxisSimulationTests(unittest.TestCase):
    def test_null_population_delta_is_zero(self):
        self.assertEqual(
            sim.expected_delta(0.0, 0.45, 0.55, 0.75, 0.8, 0.55),
            0.0,
        )

    def test_positive_population_delta_is_bounded(self):
        value = sim.expected_delta(0.12, 0.45, 0.55, 0.75, 0.8, 0.55)
        self.assertGreater(value, 0.0)
        self.assertLess(value, 1.0)
        self.assertAlmostEqual(value, 0.0669837051, places=9)

    def test_panel_responses_are_paired_delta_categories(self):
        panel = sim.draw_panel(
            np.random.default_rng(7), annotators=4, mu=0.12,
            works=5, performers=3,
        )
        self.assertEqual(panel.shape, (5, 3, 4))
        self.assertTrue(np.isin(panel, (-1.0, 0.0, 1.0)).all())

    def test_three_way_multiplicity_is_a_product(self):
        cube = np.arange(8, dtype=np.float64).reshape(2, 2, 2)
        work = np.array([[2.0, 0.0]])
        performer = np.array([[0.0, 2.0]])
        annotator = np.array([[1.0, 1.0]])
        mean = sim.multiway_pigeonhole_means(
            cube, work, performer, annotator
        )
        # Repeated work 0 × repeated performer 1 × both annotators.
        self.assertEqual(float(mean[0]), float(cube[0, 1, :].mean()))

    def test_three_way_bootstrap_is_axis_relabel_invariant(self):
        cube = np.arange(24, dtype=np.float64).reshape(3, 2, 4)
        work = np.array([[2, 0, 1], [0, 1, 2]], dtype=np.float64)
        performer = np.array([[1, 1], [2, 0]], dtype=np.float64)
        annotator = np.array([[1, 0, 1, 1], [0, 2, 1, 0]], dtype=np.float64)
        expected = sim.multiway_pigeonhole_means(
            cube, work, performer, annotator
        )
        wi = np.array([2, 0, 1])
        pi = np.array([1, 0])
        ai = np.array([3, 1, 0, 2])
        actual = sim.multiway_pigeonhole_means(
            cube[np.ix_(wi, pi, ai)],
            work[:, wi],
            performer[:, pi],
            annotator[:, ai],
        )
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12)

    def test_fixed_seed_replays_identically(self):
        first = sim.simulate_design(
            annotators=4, mu=0.12, replications=8,
            bootstrap_replicates=17, seed=1234,
        )
        second = sim.simulate_design(
            annotators=4, mu=0.12, replications=8,
            bootstrap_replicates=17, seed=1234,
        )
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
