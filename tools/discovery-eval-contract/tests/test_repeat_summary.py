from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from summarize_repeats import aggregate, wilson_interval  # noqa: E402
from test_cross_validation import bound_pair  # noqa: E402


HEAD = "0123456789abcdef0123456789abcdef01234567"


def build_group(successes: list[bool], episode_id: str = "episode-a"):
    episode, prototype, _ = bound_pair()
    episode["episode_id"] = episode_id
    episode["repeat_protocol"]["planned_trials"] = len(successes)
    episode_bytes = json.dumps(episode, separators=(",", ":"), sort_keys=True).encode()
    digest = hashlib.sha256(episode_bytes).hexdigest()
    receipts = []
    for index, success in enumerate(successes, start=1):
        receipt = json.loads(json.dumps(prototype))
        receipt["episode_manifest_sha256"] = digest
        receipt["exact_head"] = HEAD
        receipt["trial"]["trial_group_id"] = f"group-{episode_id}"
        receipt["trial"]["repeat_index"] = index
        receipt["terminal_disposition"] = "PASS" if success else "FAIL"
        receipt["gate_results"] = [
            {"gate_id": "fixture-gate", "outcome": "PASS" if success else "FAIL"}
        ]
        receipts.append(receipt)
    return digest, episode, episode_bytes, receipts


class RepeatSummaryTests(unittest.TestCase):
    def test_wilson_handles_empty_denominator(self):
        self.assertIsNone(wilson_interval(0, 0))

    def test_wilson_interval_bounds_rate(self):
        low, high = wilson_interval(8, 10)
        self.assertLess(low, 0.8)
        self.assertGreater(high, 0.8)

    def test_pass_at_k_and_pass_all_k_are_distinct(self):
        digest, episode, raw, receipts = build_group([True, False, False, False, False])
        report, errors = aggregate({digest: (episode, raw)}, receipts, HEAD)
        self.assertEqual(errors, [])
        row = report["strata"][0]
        self.assertEqual(row["pass_at_k"]["rate"], 1.0)
        self.assertEqual(row["pass_all_k"]["rate"], 0.0)

    def test_all_repeats_pass_both_metrics(self):
        digest, episode, raw, receipts = build_group([True, True, True])
        report, errors = aggregate({digest: (episode, raw)}, receipts, HEAD)
        self.assertEqual(errors, [])
        row = report["strata"][0]
        self.assertEqual(row["pass_at_k"]["rate"], 1.0)
        self.assertEqual(row["pass_all_k"]["rate"], 1.0)

    def test_incomplete_group_is_not_silently_scored(self):
        digest, episode, raw, receipts = build_group([True, True, True])
        report, errors = aggregate({digest: (episode, raw)}, receipts[:2], HEAD)
        self.assertEqual(errors, [])
        row = report["strata"][0]
        self.assertEqual(row["complete_episode_groups"], 0)
        self.assertEqual(row["incomplete_episode_groups"], 1)
        self.assertIsNone(row["pass_at_k"]["rate"])

    def test_duplicate_repeat_index_is_non_comparable(self):
        digest, episode, raw, receipts = build_group([True, True, True])
        receipts[1]["trial"]["repeat_index"] = 1
        report, errors = aggregate({digest: (episode, raw)}, receipts, HEAD)
        self.assertTrue(errors)
        self.assertEqual(report["strata"][0]["non_comparable_episode_groups"], 1)

    def test_harness_change_across_repeats_is_non_comparable(self):
        digest, episode, raw, receipts = build_group([True, True, True])
        receipts[2]["system"]["harness_config_sha256"] = "e" * 64
        report, errors = aggregate({digest: (episode, raw)}, receipts, HEAD)
        self.assertTrue(errors)
        self.assertEqual(report["strata"][0]["non_comparable_episode_groups"], 1)


    def test_distinct_systems_on_same_manifest_have_separate_strata(self):
        digest, episode, raw, system_a = build_group([True, False, False], episode_id="same-episode")
        _, _, _, system_b = build_group([False, False, False], episode_id="same-episode")
        for receipt in system_b:
            receipt["trial"]["trial_group_id"] = "group-system-b"
            receipt["system"]["model_id"] = "different-model"
            receipt["system"]["harness_config_sha256"] = "e" * 64
        all_receipts = system_a + system_b
        report, errors = aggregate({digest: (episode, raw)}, all_receipts, HEAD)
        self.assertEqual(errors, [])
        self.assertEqual(len(report["strata"]), 2)
        by_model = {
            row["system_identity"]["system"]["model_id"]: row
            for row in report["strata"]
        }
        incumbent = by_model["fixture-model"]
        challenger = by_model["different-model"]
        self.assertEqual(incumbent["complete_episode_groups"], 1)
        self.assertEqual(challenger["complete_episode_groups"], 1)
        self.assertEqual(incumbent["pass_at_k"]["rate"], 1.0)
        self.assertEqual(challenger["pass_at_k"]["rate"], 0.0)
        self.assertEqual(incumbent["pass_all_k"]["rate"], 0.0)
        self.assertEqual(challenger["pass_all_k"]["rate"], 0.0)

    def test_same_system_multiple_trial_groups_share_one_stratum(self):
        digest, episode, raw, system_a = build_group([True, True, True], episode_id="same-episode")
        _, _, _, system_b = build_group([True, True, True], episode_id="same-episode")
        for receipt in system_b:
            receipt["trial"]["trial_group_id"] = "group-system-a-repeat-2"
        report, errors = aggregate({digest: (episode, raw)}, system_a + system_b, HEAD)
        self.assertEqual(errors, [])
        self.assertEqual(len(report["strata"]), 1)
        self.assertEqual(report["strata"][0]["complete_episode_groups"], 2)


    def test_cost_summary_keeps_experiments_separate_from_tool_calls(self):
        digest, episode, raw, receipts = build_group([True, True, False], episode_id="cost-episode")
        report, errors = aggregate({digest: (episode, raw)}, receipts, HEAD)
        self.assertEqual(errors, [])
        metrics = report["strata"][0]["cost_summary"]["metrics"]
        self.assertEqual(metrics["experiments"]["measured"]["total"], 3.0)
        self.assertEqual(metrics["experiments"]["measured"]["mean"], 1.0)
        self.assertEqual(metrics["tool_calls"]["measured"]["total"], 24.0)
        self.assertEqual(metrics["experiments"]["unit"], "experiments")
        self.assertEqual(metrics["tool_calls"]["unit"], "calls")

    def test_unavailable_and_estimated_costs_are_not_zero_filled_or_combined(self):
        digest, episode, raw, receipts = build_group([True, False, False], episode_id="cost-status-episode")
        receipts[1]["cost_ledger"]["api_cost_usd"] = {
            "status": "measured", "value": 0.10, "unit": "USD"
        }
        report, errors = aggregate({digest: (episode, raw)}, receipts, HEAD)
        self.assertEqual(errors, [])
        metrics = report["strata"][0]["cost_summary"]["metrics"]
        self.assertEqual(metrics["api_cost_usd"]["estimated"]["count"], 2)
        self.assertAlmostEqual(metrics["api_cost_usd"]["estimated"]["total"], 0.08)
        self.assertEqual(metrics["api_cost_usd"]["measured"]["count"], 1)
        self.assertAlmostEqual(metrics["api_cost_usd"]["measured"]["total"], 0.10)
        self.assertEqual(metrics["energy_wh"]["unavailable_count"], 3)
        self.assertIsNone(metrics["energy_wh"]["measured"]["total"])

    def test_unknown_manifest_digest_is_reported(self):
        digest, episode, raw, receipts = build_group([True, True])
        receipts[0]["episode_manifest_sha256"] = "f" * 64
        report, errors = aggregate({digest: (episode, raw)}, receipts, HEAD)
        self.assertTrue(errors)
        self.assertEqual(report["error_count"], len(errors))


if __name__ == "__main__":
    unittest.main()
