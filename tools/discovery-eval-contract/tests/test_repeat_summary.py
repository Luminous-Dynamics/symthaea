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

    def test_unknown_manifest_digest_is_reported(self):
        digest, episode, raw, receipts = build_group([True, True])
        receipts[0]["episode_manifest_sha256"] = "f" * 64
        report, errors = aggregate({digest: (episode, raw)}, receipts, HEAD)
        self.assertTrue(errors)
        self.assertEqual(report["error_count"], len(errors))


if __name__ == "__main__":
    unittest.main()
