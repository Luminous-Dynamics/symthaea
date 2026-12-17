"""Run the language-neutral JSONL history-dependence known-answer corpus."""

import json
import math
import unittest
from pathlib import Path

from history_conditional_reference import Row, Signal, posterior


FIXTURE_DIR = Path(__file__).with_name("history_dependence_v0_1")


class HistoryDependenceFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((FIXTURE_DIR / "manifest.json").read_text())
        cls.cases = [
            json.loads(line)
            for line in (FIXTURE_DIR / "cases.jsonl").read_text().splitlines()
            if line.strip()
        ]

    def test_manifest_matches_corpus(self):
        self.assertEqual(self.manifest["benchmark_id"], "ORSE14-HISTORY-DEPENDENCE-0.1")
        self.assertEqual(self.manifest["case_count"], len(self.cases))
        self.assertEqual(len({case["case_id"] for case in self.cases}), len(self.cases))

    def test_all_cases_match_declared_behavior(self):
        for case in self.cases:
            states = case["prior"]
            observations = [
                Signal(channel=item["channel"], outcome=item["outcome"])
                for item in case["observations"]
            ]
            rows = [
                Row(
                    channel=row["channel"],
                    prefix=tuple(
                        Signal(channel=item["channel"], outcome=item["outcome"])
                        for item in row["prefix"]
                    ),
                    outcomes=row["outcomes"],
                )
                for row in case["rows"]
            ]
            expected_error = case["expected_error"]
            if expected_error is not None:
                error_text = {
                    "unmodeled_history": "unmodeled or ambiguous history",
                    "zero_likelihood": "zero-likelihood sequence",
                }[expected_error["kind"]]
                with self.subTest(case=case["case_id"]):
                    with self.assertRaisesRegex(
                        ValueError,
                        rf"{error_text} at step {expected_error['step']}",
                    ):
                        posterior(states, observations, rows)
                continue

            actual, _ = posterior(states, observations, rows)
            expected = case["expected_posterior"]
            with self.subTest(case=case["case_id"]):
                for state_id, probability in expected.items():
                    self.assertTrue(math.isclose(
                        actual[state_id], probability, abs_tol=1e-12
                    ))
                naive = case["naive_independence_posterior_A"]
                self.assertIsNotNone(naive)
                if case["track"] in ("dependence_duplicate", "dependence_shared_noise"):
                    self.assertGreater(naive, actual["A"] + 0.08)
                elif case["track"] == "independent_control":
                    self.assertTrue(math.isclose(naive, actual["A"], abs_tol=1e-12))


if __name__ == "__main__":
    unittest.main()
