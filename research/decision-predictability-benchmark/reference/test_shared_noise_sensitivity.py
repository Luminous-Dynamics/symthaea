"""Known-answer checks for shared-noise evidence dependence."""

import json
import math
import unittest
from pathlib import Path

from shared_noise_sensitivity import run


class SharedNoiseSensitivityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run()
        cls.frozen = json.loads(
            (Path(__file__).with_name("shared_noise_sensitivity.json")).read_text()
        )

    def test_independent_limit_matches_naive_fusion(self):
        row = self.result["sweep"][0]
        self.assertTrue(math.isclose(
            row["conditional_posterior_A"],
            row["naive_independence_posterior_A"],
            abs_tol=1e-12,
        ))

    def test_common_mode_noise_removes_incremental_information(self):
        row = self.result["sweep"][2]
        self.assertTrue(math.isclose(row["conditional_posterior_A"], 0.8, abs_tol=1e-12))
        self.assertGreater(row["overconfidence_delta"], 0.08)

    def test_stronger_dependence_increases_naive_overconfidence(self):
        rows = self.result["sweep"]
        deltas = [row["overconfidence_delta"] for row in rows]
        self.assertEqual(deltas, sorted(deltas))
        self.assertGreater(deltas[-1], 0.10)

    def test_marginal_probabilities_are_preserved_across_sweep(self):
        for row in self.result["sweep"]:
            # The sweep changes dependence, not either channel's marginal rate.
            self.assertTrue(math.isclose(
                row["naive_independence_posterior_A"],
                self.frozen["sweep"][0]["naive_independence_posterior_A"],
                abs_tol=1e-12,
            ))

    def test_frozen_results_match_reference(self):
        self.assertEqual(len(self.result["sweep"]), len(self.frozen["sweep"]))
        for actual, expected in zip(self.result["sweep"], self.frozen["sweep"]):
            for key in actual:
                self.assertTrue(math.isclose(
                    actual[key], expected[key], abs_tol=1e-12
                ), msg=f"{key} differs at rho={actual['rho']}")


if __name__ == "__main__":
    unittest.main()
