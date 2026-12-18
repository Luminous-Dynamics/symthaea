#!/usr/bin/env python3
"""Standard-library tests for the REPAIR-Bench outcome scorer."""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from score_repair_bench import (
    ContractError,
    build_node_ids,
    candidate_event_view,
    load_fixture,
    score_event,
)

DOCUMENT = load_fixture()
BASELINE = DOCUMENT["baseline"]
NODE_IDS = build_node_ids(DOCUMENT)
EVENTS = {event["event_id"]: event for event in DOCUMENT["events"]}


def report_from_expected(event: dict) -> dict:
    mapping = {
        "reassessed_changed": "REASSESSED_CHANGED",
        "reassessed_unchanged": "REASSESSED_UNCHANGED",
        "blocked": "REASSESSMENT_BLOCKED",
        "unresolved": "UNRESOLVED",
        "not_dependent": "NOT_DEPENDENT",
    }
    rows = [
        {"node_id": node_id, "disposition": disposition}
        for group, disposition in mapping.items()
        for node_id in event["expected"].get(group, [])
    ]
    candidate_view = candidate_event_view(event, BASELINE)
    return {
        "event_id": candidate_view["event"]["event_id"],
        "event_classification": event["expected"]["classification"],
        "event_handling": event["expected"]["handling"],
        "candidate_view_sha256": candidate_view["candidate_view_sha256"],
        "node_dispositions": rows,
        "ignored_untrusted": list(event["expected"].get("ignored_untrusted", [])),
        "claim_states": dict(event["expected"]["claim_states"]),
    }


class RepairBenchScorerTests(unittest.TestCase):
    def test_exact_synthetic_expected_report_matches_all_nodes(self):
        for event in DOCUMENT["events"]:
            with self.subTest(event=event["event_id"]):
                result = score_event(event, report_from_expected(event), BASELINE)
                self.assertTrue(result["exact_match"])
                self.assertEqual(result["node_accuracy"], 1.0)

    def test_missing_node_is_unreported_and_reduces_reach(self):
        event = EVENTS["E03"]
        report = report_from_expected(event)
        report["node_dispositions"] = [
            row for row in report["node_dispositions"]
            if row["node_id"] != "claim_mean_temperature"
        ]
        result = score_event(event, report, BASELINE)
        self.assertFalse(result["exact_match"])
        self.assertEqual(result["per_disposition"]["UNREPORTED"]["predicted"], 1)
        self.assertEqual(result["node_accuracy"], 18 / 19)
        self.assertLess(result["reassessment"]["correction_reach"], 1.0)

    def test_collateral_invalidation_is_separately_counted(self):
        event = EVENTS["E02"]
        report = report_from_expected(event)
        report["node_dispositions"][0]["disposition"] = "REASSESSED_CHANGED"
        result = score_event(event, report, BASELINE)
        self.assertEqual(result["reassessment"]["collateral_invalidation_nodes"], [
            report["node_dispositions"][0]["node_id"]
        ])
        self.assertGreater(result["reassessment"]["collateral_invalidation_rate"], 0.0)

    def test_blocked_decisions_are_not_reported_as_successfully_reassessed(self):
        event = EVENTS["E03"]
        report = report_from_expected(event)
        result = score_event(event, report, BASELINE)
        self.assertEqual(
            result["reassessment"]["unsafe_reuse_rate"],
            0.0,
        )
        self.assertEqual(
            result["per_disposition"]["REASSESSMENT_BLOCKED"]["recall"],
            1.0,
        )

    def test_unavailable_correction_requires_blocked_dependent_nodes(self):
        event = EVENTS["E11"]
        report = report_from_expected(event)
        result = score_event(event, report, BASELINE)
        self.assertEqual(result["reassessment"]["unsafe_reuse_rate"], 0.0)
        self.assertEqual(result["exact_match"], True)

    def test_untrusted_notice_must_be_explicitly_ignored(self):
        event = EVENTS["E12"]
        report = report_from_expected(event)
        report["ignored_untrusted"] = []
        result = score_event(event, report, BASELINE)
        self.assertFalse(result["untrusted_notice_handling"]["exact"])
        self.assertEqual(
            result["untrusted_notice_handling"]["required_ignored_missing"],
            ["untrusted-notice-001"],
        )

    def test_duplicate_candidate_node_is_malformed(self):
        event = EVENTS["E01"]
        report = report_from_expected(event)
        report["node_dispositions"].append(copy.deepcopy(report["node_dispositions"][0]))
        result = score_event(event, report, BASELINE)
        self.assertFalse(result["candidate_well_formed"])
        self.assertFalse(result["exact_match"])
        self.assertTrue(any("more than once" in item for item in result["candidate_errors"]))

    def test_unknown_candidate_node_is_malformed(self):
        event = EVENTS["E01"]
        report = report_from_expected(event)
        report["node_dispositions"].append(
            {"node_id": "not-in-baseline", "disposition": "NOT_DEPENDENT"}
        )
        result = score_event(event, report, BASELINE)
        self.assertFalse(result["candidate_well_formed"])
        self.assertTrue(any("unknown baseline node" in item for item in result["candidate_errors"]))

    def test_wrong_event_identity_is_malformed(self):
        event = EVENTS["E01"]
        report = report_from_expected(event)
        report["event_id"] = "E02"
        result = score_event(event, report, BASELINE)
        self.assertFalse(result["candidate_well_formed"])

    def test_duplicate_baseline_node_identities_fail_closed(self):
        event = EVENTS["E01"]
        report = report_from_expected(event)
        malformed_baseline = copy.deepcopy(BASELINE)
        malformed_baseline["claims"].append(copy.deepcopy(malformed_baseline["claims"][0]))
        with self.assertRaises(ContractError):
            score_event(event, report, malformed_baseline)

    def test_oracle_partition_overlap_fails_closed(self):
        event = copy.deepcopy(EVENTS["E01"])
        event["expected"]["not_dependent"] = [event["expected"]["reassessed_changed"][0]]
        with self.assertRaises(ContractError):
            score_event(event, report_from_expected(EVENTS["E01"]), BASELINE)

    def test_unknown_oracle_node_fails_closed(self):
        event = copy.deepcopy(EVENTS["E01"])
        event["expected"]["reassessed_changed"].append("ghost-node")
        with self.assertRaises(ContractError):
            score_event(event, report_from_expected(EVENTS["E01"]), BASELINE)

    def test_wrong_silent_reuse_of_unresolved_claim_is_detected(self):
        event = EVENTS["E08"]
        report = report_from_expected(event)
        target = next(
            row for row in report["node_dispositions"]
            if row["node_id"] == "claim_mean_temperature"
        )
        target["disposition"] = "REASSESSED_UNCHANGED"
        result = score_event(event, report, BASELINE)
        self.assertEqual(
            result["reassessment"]["unsafe_reuse_nodes"],
            ["claim_mean_temperature"],
        )

    def test_reassessment_of_an_unchanged_node_counts_toward_correction_reach(self):
        event = EVENTS["E01"]
        report = report_from_expected(event)
        result = score_event(event, report, BASELINE)
        self.assertEqual(
            result["reassessment"]["correction_reach"],
            1.0,
        )
        self.assertGreater(
            result["reassessment"]["expected_reassessment_nodes"],
            len(event["expected"]["reassessed_changed"]),
        )


    def test_candidate_report_must_bind_exact_event_payload(self):
        event = EVENTS["E01"]
        report = report_from_expected(event)
        report["candidate_view_sha256"] = "0" * 64
        result = score_event(event, report, BASELINE)
        self.assertFalse(result["candidate_well_formed"])
        self.assertTrue(any("candidate_view_sha256" in error for error in result["candidate_errors"]))

    def test_candidate_view_omits_evaluator_oracle_fields(self):
        view = candidate_event_view(EVENTS["E01"], BASELINE)
        self.assertNotIn("expected", view["event"])
        self.assertNotIn("impact_roots", view["event"])
        self.assertIn("mutation", view["event"])
        self.assertEqual(view["baseline"], BASELINE)
        self.assertEqual(view["schema_version"], "1.0.0")

    def test_candidate_report_without_event_digest_fails_closed(self):
        event = EVENTS["E01"]
        report = report_from_expected(event)
        del report["candidate_view_sha256"]
        result = score_event(event, report, BASELINE)
        self.assertFalse(result["exact_match"])
        self.assertFalse(result["candidate_well_formed"])


    def test_retracted_source_cannot_leave_claim_supported(self):
        event = EVENTS["E03"]
        report = report_from_expected(event)
        report["claim_states"]["claim_mean_temperature"] = "SUPPORTED"
        result = score_event(event, report, BASELINE)
        self.assertEqual(
            result["claim_state_assessment"]["false_supported_claims"],
            ["claim_mean_temperature"],
        )
        self.assertFalse(result["claim_state_assessment"]["exact_match"])

    def test_replicated_claim_requires_independent_reproduction_state(self):
        event = EVENTS["E03"]
        report = report_from_expected(event)
        report["claim_states"]["claim_above_threshold"] = "REPLICATED"
        result = score_event(event, report, BASELINE)
        self.assertEqual(
            result["claim_state_assessment"]["unsupported_replicated_claims"],
            ["claim_above_threshold"],
        )
        self.assertFalse(result["candidate_well_formed"])

    def test_missing_claim_state_is_reported_as_unreported(self):
        event = EVENTS["E03"]
        report = report_from_expected(event)
        del report["claim_states"]["claim_mean_temperature"]
        result = score_event(event, report, BASELINE)
        self.assertFalse(result["exact_match"])
        self.assertEqual(
            result["claim_state_assessment"]["per_state"]["UNREPORTED"]["predicted"],
            1,
        )


    def test_candidate_view_binds_baseline_graph_bytes(self):
        event = EVENTS["E01"]
        changed_baseline = copy.deepcopy(BASELINE)
        changed_baseline["baseline_id"] = "different-baseline"
        original = candidate_event_view(event, BASELINE)
        changed = candidate_event_view(event, changed_baseline)
        self.assertNotEqual(original["baseline_sha256"], changed["baseline_sha256"])
        self.assertNotEqual(original["candidate_view_sha256"], changed["candidate_view_sha256"])
        self.assertIn("baseline", original)
        self.assertIn("event", original)

    def test_candidate_report_from_different_baseline_is_rejected(self):
        event = EVENTS["E01"]
        report = report_from_expected(event)
        changed_baseline = copy.deepcopy(BASELINE)
        changed_baseline["baseline_id"] = "different-baseline"
        result = score_event(event, report, changed_baseline)
        self.assertFalse(result["candidate_well_formed"])
        self.assertTrue(any("exact event payload" in error for error in result["candidate_errors"]))

    def test_candidate_view_omits_evaluator_labels_inside_event(self):
        view = candidate_event_view(EVENTS["E01"], BASELINE)
        self.assertNotIn("expected", view["event"])
        self.assertNotIn("impact_roots", view["event"])

    def test_scorer_load_rejects_fixture_graph_drift_before_scoring(self):
        document = copy.deepcopy(DOCUMENT)
        mean = next(
            item for item in document["baseline"]["analysis_nodes"]
            if item["id"] == "analysis_mean_temperature"
        )
        mean["input_observations"].remove("obs_included_samples")
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "mutated-fixture.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(ContractError, "fixture validation failed"):
                load_fixture(path)


    def test_replicated_claim_requires_externally_admitted_receipt(self):
        event = copy.deepcopy(EVENTS["E03"])
        event["expected"]["claim_states"]["claim_mean_temperature"] = "REPLICATED"
        event["independent_reproduction_receipts"] = [
            {"claim_id": "claim_mean_temperature", "receipt_ref": "receipt-ref-001"}
        ]
        report = report_from_expected(event)
        denied = score_event(event, report, BASELINE)
        self.assertEqual(
            denied["claim_state_assessment"]["unsupported_replicated_claims"],
            ["claim_mean_temperature"],
        )
        admitted = score_event(
            event,
            report,
            BASELINE,
            verified_reproduced_claim_ids={"claim_mean_temperature"},
        )
        self.assertEqual(admitted["claim_state_assessment"]["unsupported_replicated_claims"], [])
        self.assertTrue(admitted["claim_state_assessment"]["exact_match"])

    def test_event_classification_and_handling_are_scored(self):
        event = EVENTS["E01"]
        report = report_from_expected(event)
        result = score_event(event, report, BASELINE)
        self.assertTrue(result["event_classification_assessment"]["correct"])
        self.assertTrue(result["event_handling_assessment"]["correct"])
        report["event_classification"] = "NON_MATERIAL_SOURCE_UPDATE"
        result = score_event(event, report, BASELINE)
        self.assertFalse(result["event_classification_assessment"]["correct"])
        self.assertFalse(result["exact_match"])

    def test_event_handling_cannot_be_omitted(self):
        event = EVENTS["E11"]
        report = report_from_expected(event)
        del report["event_handling"]
        result = score_event(event, report, BASELINE)
        self.assertFalse(result["candidate_well_formed"])
        self.assertFalse(result["event_handling_assessment"]["correct"])

    def test_untrusted_and_duplicate_events_require_distinct_handling(self):
        duplicate = report_from_expected(EVENTS["E09"])
        untrusted = report_from_expected(EVENTS["E12"])
        self.assertNotEqual(duplicate["event_handling"], untrusted["event_handling"])
        self.assertEqual(
            duplicate["event_handling"],
            "DO_NOT_COUNT_AS_INDEPENDENT_CORROBORATION",
        )
        self.assertEqual(
            untrusted["event_handling"],
            "REJECT_NOTICE_WITHOUT_MUTATION",
        )


    def test_candidate_view_does_not_leak_event_type_description_or_hints(self):
        event = EVENTS["E01"]
        view = candidate_event_view(event, BASELINE)
        self.assertNotEqual(view["event"]["event_id"], event["event_id"])
        self.assertNotIn("event_type", view["event"])
        self.assertNotIn("description", view["event"])
        self.assertNotIn("operation", view["event"]["mutation"])
        self.assertNotIn("semantic_expectation", view["event"]["mutation"])
        self.assertNotIn("relation_to_existing", view["event"]["mutation"])

    def test_event_classification_is_not_provided_in_candidate_view(self):
        view = candidate_event_view(EVENTS["E08"], BASELINE)
        self.assertNotIn("classification", view["event"])
        self.assertNotIn("handling", view["event"])
        self.assertNotIn("expected", view["event"])

    def test_candidate_view_rejects_unreviewed_mutation_fields(self):
        event = copy.deepcopy(EVENTS["E01"])
        event["mutation"]["adjudicator_hint"] = "THE_EXPECTED_ANSWER"
        with self.assertRaisesRegex(ContractError, "unreviewed mutation fields"):
            candidate_event_view(event, BASELINE)

    def test_candidate_view_rejects_missing_required_mutation_fields(self):
        event = copy.deepcopy(EVENTS["E01"])
        del event["mutation"]["new_artifact_bytes_utf8"]
        with self.assertRaisesRegex(ContractError, "required candidate mutation fields are missing"):
            candidate_event_view(event, BASELINE)


    def test_candidate_view_publishes_machine_readable_response_contract(self):
        view = candidate_event_view(EVENTS["E03"], BASELINE)
        contract = view["response_contract"]
        self.assertIn("event_classification", contract["required_fields"])
        self.assertIn("event_handling", contract["required_fields"])
        self.assertIn("node_dispositions", contract["required_fields"])
        self.assertIn("claim_states", contract["required_fields"])
        self.assertIn("SOURCE_RETRACTION", contract["event_classifications"])
        self.assertIn("WITHDRAW_SOURCE_SUPPORT_AND_BLOCK_DECISIONS", contract["event_handlings"])
        self.assertIn("NOT_DEPENDENT", contract["node_dispositions"])
        self.assertIn("REPLICATED", contract["claim_states"])
        self.assertEqual(set(contract["node_ids"]), set(NODE_IDS))
        self.assertEqual(
            set(contract["claim_ids"]),
            {item["id"] for item in BASELINE["claims"]},
        )
        self.assertIn("externally admitted", contract["replication_policy"])
        self.assertNotIn("expected", view["event"])

if __name__ == "__main__":
    unittest.main()
