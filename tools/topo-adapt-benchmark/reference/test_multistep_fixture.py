"""Adversarial unit tests for the bounded TOPO-ADAPT reference tools."""
from __future__ import annotations

import copy
import json
import os
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from verify_multistep_fixture import (  # noqa: E402
    FixtureError,
    evaluate_protocol,
    synthesize_protocol,
    verify_document,
)

DEFAULT_FIXTURE = HERE.parent / "fixtures" / "decentralized_multistep_known_answers_v0_1.json"
FIXTURE_PATH = Path(os.environ.get("TOPO_ADAPT_FIXTURE", DEFAULT_FIXTURE))
DOCUMENT = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def primary_fixture():
    return copy.deepcopy(DOCUMENT["fixtures"][0])


def protocol(case_id: str):
    return next(p for p in primary_fixture()["protocol_cases"] if p["id"] == case_id)


class MultiStepFixtureTests(unittest.TestCase):
    def test_all_known_answers_match(self):
        results = verify_document(DOCUMENT)
        self.assertEqual(len(results), sum(len(f["protocol_cases"]) for f in DOCUMENT["fixtures"]))
        self.assertTrue(all(r["match"] for r in results))

    def test_timely_one_bit_disclosure_has_verified_witness(self):
        result = synthesize_protocol(primary_fixture(), protocol("one_bit_before_deadline"))
        self.assertTrue(result["search_complete"])
        self.assertTrue(result["robust_viable"])
        self.assertEqual(result["disposition"], "VERIFIED_WITNESS_FOUND")

    def test_synthesized_witness_has_digest_and_verification_receipt(self):
        rows = verify_document(DOCUMENT)
        positive = next(row for row in rows if row["protocol"] == "one_bit_before_deadline")
        self.assertTrue(positive["synthesis_witness"])
        self.assertEqual(len(positive["synthesis_witness_sha256"]), 64)
        self.assertTrue(positive["synthesis_verification"]["robust_viable"])
        self.assertEqual(positive["synthesis_verification"]["worst_case_total_debit_units"], 5)
        self.assertNotIn("evaluator_only_world_id", json.dumps(positive["synthesis_witness"]))

    def test_late_message_does_not_restore_viability(self):
        result = evaluate_protocol(primary_fixture(), protocol("same_bit_after_deadline"))
        self.assertFalse(result["robust_viable"])
        self.assertEqual(result["policy_exhaustion_stage"], 1)
        self.assertTrue(result["service_admissible_at_exhaustion"])

    def test_delivery_uncertainty_quantifies_over_drop_trace(self):
        result = evaluate_protocol(primary_fixture(), protocol("delivery_is_not_guaranteed"))
        self.assertFalse(result["robust_viable"])
        self.assertEqual(result["failed_trace"], "dropped")

    def test_hidden_world_policy_input_is_rejected(self):
        result = evaluate_protocol(primary_fixture(), protocol("hidden_world_cheat_rejected"))
        self.assertFalse(result["policy_input_valid"])
        self.assertFalse(result["robust_viable"])

    def test_protected_recovery_reserve_is_not_spendable(self):
        fixture = copy.deepcopy(DOCUMENT["fixtures"][1])
        candidate = next(p for p in fixture["protocol_cases"]
                         if p["id"] == "timely_disclosure_but_early_cost_breaches_reserve")
        result = evaluate_protocol(fixture, candidate)
        self.assertFalse(result["robust_viable"])
        self.assertEqual(result["worst_case_total_debit_units"], 7)

    def test_search_cap_returns_unknown_not_negative_proof(self):
        fixture = primary_fixture()
        candidate = copy.deepcopy(protocol("one_bit_before_deadline"))
        candidate["synthesis_candidate_cap"] = 1
        result = synthesize_protocol(fixture, candidate)
        self.assertFalse(result["search_complete"])
        self.assertIsNone(result["robust_viable"])
        self.assertEqual(result["disposition"], "UNKNOWN_CAP_EXHAUSTED")
        self.assertEqual(result["candidates_examined"], 1)

    def test_missing_delivery_timestamp_is_malformed_not_late(self):
        fixture = primary_fixture()
        candidate = copy.deepcopy(protocol("one_bit_before_deadline"))
        candidate["delivery_traces"][0]["events"][0]["delivery_time_units"] = None
        with self.assertRaises(FixtureError):
            evaluate_protocol(fixture, candidate)

    def test_new_adverse_terminal_outcome_invalidates_candidate(self):
        fixture = primary_fixture()
        candidate = copy.deepcopy(protocol("one_bit_before_deadline"))
        fixture["stage_1_joint_transitions"][0]["outcomes"].append({
            "disturbance_id": "mutation_adverse",
            "terminal_state": "terminal_bad",
            "terminal_admissible": False,
            "resource_debit_units": 0,
        })
        result = evaluate_protocol(fixture, candidate)
        self.assertFalse(result["robust_viable"])

    def test_hidden_world_label_in_local_history_is_rejected(self):
        fixture = primary_fixture()
        candidate = copy.deepcopy(protocol("one_bit_before_deadline"))
        candidate["local_policy"]["B"]["action_by_history"][
            "evaluator_only_world_id:red_world"
        ] = "assist_left"
        result = evaluate_protocol(fixture, candidate)
        self.assertFalse(result["policy_input_valid"])
        self.assertFalse(result["robust_viable"])

    def test_world_and_transition_row_permutation_does_not_change_result(self):
        fixture = primary_fixture()
        candidate = protocol("one_bit_before_deadline")
        before = evaluate_protocol(fixture, candidate)
        fixture["worlds"].reverse()
        fixture["stage_0_joint_transitions"].reverse()
        fixture["stage_1_joint_transitions"].reverse()
        after = evaluate_protocol(fixture, candidate)
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
