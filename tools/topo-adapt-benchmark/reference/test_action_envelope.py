"""Adversarial tests for KCRV action-envelope synthesis."""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from verify_action_envelope import (
    ActionEnvelopeError,
    synthesize_action_envelope,
    verify_policy_profile,
)

FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "knowledge_conditioned_action_envelope_v0_1.json"
)


class ActionEnvelopeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.document = json.loads(FIXTURE.read_text(encoding="utf-8"))
        cls.report = synthesize_action_envelope(cls.document)

    def test_frozen_fixture_known_answers_match(self) -> None:
        self.assertEqual(self.report["search_status"], "COMPLETE")
        self.assertEqual(self.report["candidate_profile_count"], 4)
        self.assertEqual(self.report["viable_profile_count"], 3)

    def test_both_agents_have_both_actions_in_the_union_of_viable_profiles(self) -> None:
        self.assertEqual(
            self.report["supported_action_sets"],
            {"A": ["hold", "isolate"], "B": ["hold", "isolate"]},
        )

    def test_union_of_local_action_sets_is_not_a_safe_cartesian_product(self) -> None:
        self.assertFalse(self.report["projected_cartesian_product_is_safe"])
        self.assertEqual(
            self.report["unsafe_projected_pairs"],
            [{"A": "isolate", "B": "isolate"}],
        )

    def test_exact_joint_relation_preserves_three_of_four_pairs(self) -> None:
        self.assertEqual(
            self.report["safe_joint_action_pairs"],
            [
                {"A": "hold", "B": "hold"},
                {"A": "hold", "B": "isolate"},
                {"A": "isolate", "B": "hold"},
            ],
        )

    def test_maximum_local_rectangle_is_two_pairs_not_three(self) -> None:
        self.assertEqual(self.report["maximum_safe_rectangle_cardinality"], 2)
        self.assertEqual(len(self.report["maximum_safe_rectangles"]), 2)

    def test_safe_fallback_is_viable_but_makes_no_progress(self) -> None:
        self.assertTrue(self.report["fallback_robust_viable"])
        self.assertEqual(self.report["fallback_minimum_progress_units"], 0)

    def test_decentralized_profiles_are_not_the_centralized_upper_bound(self) -> None:
        self.assertEqual(self.report["decentralized_best_minimum_progress_units"], 1)
        self.assertEqual(self.report["decentralized_best_sum_worst_case_progress_units"], 2)
        self.assertEqual(self.report["centralized_upper_bound_minimum_progress_units"], 1)
        self.assertEqual(self.report["centralized_upper_bound_sum_worst_case_progress_units"], 3)
        self.assertFalse(self.report["centralized_upper_bound"]["is_decentralized_policy"])

    def test_jointly_isolating_is_rejected_with_hidden_world_counterexample(self) -> None:
        rejected = next(
            row for row in self.report["rejected_profiles_with_counterexamples"]
            if row["policy_by_agent"]["A"]["sector_local"] == "isolate"
            and row["policy_by_agent"]["B"]["sector_local"] == "isolate"
        )
        self.assertFalse(rejected["robust_viable"])
        self.assertEqual(rejected["failure_counterexample"]["world_id"], "reserve_stressed")
        self.assertIn(
            "protected_reserve_breach",
            rejected["failure_counterexample"]["failure_reasons"],
        )

    def test_policy_is_indexed_by_local_observation_not_world_id(self) -> None:
        bad = {
            "policy_by_agent": {
                "A": {"nominal": "hold", "reserve_stressed": "isolate"},
                "B": {"sector_local": "hold"},
            }
        }
        with self.assertRaisesRegex(ActionEnvelopeError, "forbidden_policy_input:world_id:A"):
            verify_policy_profile(self.document, bad)

    def test_missing_local_observation_class_is_rejected(self) -> None:
        bad = {
            "policy_by_agent": {
                "A": {},
                "B": {"sector_local": "hold"},
            }
        }
        with self.assertRaisesRegex(ActionEnvelopeError, "policy_observation_class_mismatch:A"):
            verify_policy_profile(self.document, bad)

    def test_every_nondeterministic_outcome_must_be_safe(self) -> None:
        changed = copy.deepcopy(self.document)
        row = next(
            row for row in changed["joint_outcomes"]
            if row["world_id"] == "nominal"
            and row["actions"] == {"A": "isolate", "B": "hold"}
        )
        row["outcomes"].append({
            "id": "adverse_secondary_outcome",
            "invariant_holds": False,
            "resource_debit_units": 3,
            "terminal_reserve_units": 7,
            "service_progress_units": 1,
        })
        policy = {"policy_by_agent": {
            "A": {"sector_local": "isolate"},
            "B": {"sector_local": "hold"},
        }}
        result = verify_policy_profile(changed, policy)
        self.assertFalse(result["robust_viable"])
        self.assertEqual(
            result["failure_counterexample"]["outcome_id"],
            "adverse_secondary_outcome",
        )

    def test_resource_receipt_mismatch_rejects_the_model(self) -> None:
        changed = copy.deepcopy(self.document)
        changed["joint_outcomes"][0]["outcomes"][0]["terminal_reserve_units"] = 9
        with self.assertRaisesRegex(ActionEnvelopeError, "resource_receipt_mismatch"):
            synthesize_action_envelope(changed)

    def test_missing_world_action_transition_rejects_the_model(self) -> None:
        changed = copy.deepcopy(self.document)
        changed["joint_outcomes"].pop()
        with self.assertRaisesRegex(ActionEnvelopeError, "joint_outcome_table_incomplete_or_extra"):
            synthesize_action_envelope(changed)

    def test_candidate_cap_returns_unknown_not_no_policy(self) -> None:
        result = synthesize_action_envelope(self.document, candidate_cap=1)
        self.assertEqual(result["search_status"], "UNKNOWN_CAP_EXHAUSTED")
        self.assertFalse(result["search_complete"])
        self.assertEqual(result["examined_profile_count"], 1)
        self.assertEqual(result["known_robust_witness_count"], 1)
        self.assertNotIn("viable_profile_count", result)

    def test_candidate_cap_must_be_positive(self) -> None:
        with self.assertRaisesRegex(ActionEnvelopeError, "candidate_cap_must_be_positive_integer"):
            synthesize_action_envelope(self.document, candidate_cap=0)

    def test_local_policy_digest_is_canonical(self) -> None:
        left = verify_policy_profile(
            self.document,
            {"policy_by_agent": {"A": {"sector_local": "hold"}, "B": {"sector_local": "isolate"}}},
        )
        right = verify_policy_profile(
            self.document,
            {"policy_by_agent": {"B": {"sector_local": "isolate"}, "A": {"sector_local": "hold"}}},
        )
        self.assertEqual(left["policy_sha256"], right["policy_sha256"])
        self.assertTrue(left["robust_viable"])


if __name__ == "__main__":
    unittest.main()
