"""Independent known-answer tests for the history-conditional reference."""

import json
import math
import unittest
from pathlib import Path

from history_conditional_reference import run


class HistoryConditionalReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run()
        cls.frozen = json.loads(
            (Path(__file__).with_name("history_conditional_reference.json")).read_text()
        )

    def test_copied_report_does_not_inflate_posterior(self):
        posterior = self.result["posterior_after_copied_report"]
        self.assertTrue(math.isclose(posterior["A"], 0.9, abs_tol=1e-12))
        self.assertTrue(math.isclose(posterior["B"], 0.1, abs_tol=1e-12))
        self.assertGreater(self.result["naive_independence_posterior_A"], 0.98)

    def test_fresh_conditional_probe_changes_belief(self):
        posterior = self.result["posterior_after_fresh_probe"]
        self.assertTrue(math.isclose(posterior["A"], 0.9, abs_tol=1e-12))
        self.assertTrue(math.isclose(posterior["B"], 0.1, abs_tol=1e-12))

    def test_historical_report_cannot_identify_post_capture_drift(self):
        self.assertTrue(math.isclose(
            self.result["historical_report_only_tv"], 0.0, abs_tol=1e-12
        ))

    def test_fresh_anchor_separates_the_two_synthetic_models(self):
        self.assertTrue(math.isclose(
            self.result["with_fresh_anchor_tv"], 0.128, abs_tol=1e-12
        ))

    def test_reference_matches_frozen_known_answer(self):
        for key in (
            "naive_independence_posterior_A",
            "historical_report_only_tv",
            "with_fresh_anchor_tv",
        ):
            self.assertTrue(math.isclose(
                self.result[key], self.frozen[key], abs_tol=1e-12
            ))
        for state in ("A", "B"):
            self.assertTrue(math.isclose(
                self.result["posterior_after_copied_report"][state],
                self.frozen["posterior_after_copied_report"][state],
                abs_tol=1e-12,
            ))


if __name__ == "__main__":
    unittest.main()
