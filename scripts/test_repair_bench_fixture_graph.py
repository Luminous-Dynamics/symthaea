#!/usr/bin/env python3
"""Adversarial tests for REPAIR-Bench graph/declared-input consistency."""
from __future__ import annotations

import copy
import json
import unittest

from validate_repair_bench_fixtures import (
    FIXTURE,
    validate_claim_state_contract,
    validate_event_classification_contract,
    validate_event_impact_partitions,
    validate_graph_contract,
)


def baseline_copy() -> dict:
    document = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return copy.deepcopy(document["baseline"])


class RepairBenchGraphContractTests(unittest.TestCase):
    def test_current_baseline_graph_matches_declared_dependencies(self):
        validate_graph_contract(baseline_copy())

    def test_missing_scope_dependency_is_rejected(self):
        baseline = baseline_copy()
        mean = next(x for x in baseline["analysis_nodes"] if x["id"] == "analysis_mean_temperature")
        mean["input_observations"].remove("obs_included_samples")
        with self.assertRaisesRegex(ValueError, "differs from direct graph predecessors"):
            validate_graph_contract(baseline)

    def test_claim_direct_dependency_mismatch_is_rejected(self):
        baseline = baseline_copy()
        claim = next(x for x in baseline["claims"] if x["id"] == "claim_above_threshold")
        claim["depends_on"] = ["analysis_mean_temperature", "obs_threshold"]
        with self.assertRaisesRegex(ValueError, "differs from direct graph predecessors"):
            validate_graph_contract(baseline)

    def test_duplicate_dependency_edge_is_rejected(self):
        baseline = baseline_copy()
        baseline["edges"].append(list(baseline["edges"][0]))
        with self.assertRaisesRegex(ValueError, "duplicate edges"):
            validate_graph_contract(baseline)

    def test_dependency_cycle_is_rejected(self):
        baseline = baseline_copy()
        baseline["edges"].append(["decision_temperature_alert", "analysis_mean_temperature"])
        with self.assertRaisesRegex(ValueError, "contains a cycle"):
            validate_graph_contract(baseline)


    def test_csv_observation_requires_declared_parser_edge(self):
        baseline = baseline_copy()
        baseline["edges"].remove(["delimited-parser", "obs_temp_s01"])
        with self.assertRaisesRegex(ValueError, "incoming artifact/parser edges differ"):
            validate_graph_contract(baseline)

    def test_threshold_claim_requires_comparator_method_edge(self):
        baseline = baseline_copy()
        baseline["edges"].remove(["threshold-comparator", "claim_above_threshold"])
        with self.assertRaisesRegex(ValueError, "differs from direct graph predecessors"):
            validate_graph_contract(baseline)

    def test_observation_cannot_be_rebound_to_another_artifact(self):
        baseline = baseline_copy()
        observation = next(x for x in baseline["observations"] if x["id"] == "obs_temp_s01")
        observation["artifact_id"] = "artifact:protocol.json"
        with self.assertRaisesRegex(ValueError, "incoming artifact/parser edges differ"):
            validate_graph_contract(baseline)


    def test_event_disposition_sets_match_graph_impact_closures(self):
        document = json.loads(FIXTURE.read_text(encoding="utf-8"))
        validate_event_impact_partitions(document["baseline"], document["events"])

    def test_wrong_event_impact_root_is_rejected(self):
        document = json.loads(FIXTURE.read_text(encoding="utf-8"))
        event = next(x for x in document["events"] if x["event_id"] == "E04")
        event["expected"]["impact_roots"] = ["artifact:data.csv"]
        with self.assertRaisesRegex(ValueError, "dependent dispositions differ from impact-root closure"):
            validate_event_impact_partitions(document["baseline"], document["events"])

    def test_mislabeled_dependent_node_is_rejected(self):
        document = json.loads(FIXTURE.read_text(encoding="utf-8"))
        event = next(x for x in document["events"] if x["event_id"] == "E07")
        event["expected"]["reassessed_unchanged"].remove("claim_above_threshold")
        event["expected"]["not_dependent"].append("claim_above_threshold")
        with self.assertRaisesRegex(ValueError, "dependent dispositions differ from impact-root closure"):
            validate_event_impact_partitions(document["baseline"], document["events"])


    def test_final_claim_states_cover_every_baseline_claim(self):
        document = json.loads(FIXTURE.read_text(encoding="utf-8"))
        validate_claim_state_contract(document["baseline"], document["events"])

    def test_missing_expected_claim_state_is_rejected(self):
        document = json.loads(FIXTURE.read_text(encoding="utf-8"))
        event = next(x for x in document["events"] if x["event_id"] == "E03")
        del event["expected"]["claim_states"]["claim_mean_temperature"]
        with self.assertRaisesRegex(ValueError, "claim_states must cover every baseline claim"):
            validate_claim_state_contract(document["baseline"], document["events"])

    def test_replicated_gold_requires_independent_receipt(self):
        document = json.loads(FIXTURE.read_text(encoding="utf-8"))
        event = next(x for x in document["events"] if x["event_id"] == "E03")
        event["expected"]["claim_states"]["claim_mean_temperature"] = "REPLICATED"
        with self.assertRaisesRegex(ValueError, "REPLICATED requires independent reproduction receipts"):
            validate_claim_state_contract(document["baseline"], document["events"])


    def test_replicated_claim_receipt_must_name_the_claim(self):
        document = json.loads(FIXTURE.read_text(encoding="utf-8"))
        event = next(x for x in document["events"] if x["event_id"] == "E03")
        event["expected"]["claim_states"]["claim_mean_temperature"] = "REPLICATED"
        event["independent_reproduction_receipts"] = [
            {"claim_id": "claim_controls_zero", "receipt_ref": "receipt-ref-001"}
        ]
        with self.assertRaisesRegex(ValueError, "each REPLICATED claim requires"):
            validate_claim_state_contract(document["baseline"], document["events"])

    def test_event_classification_and_handling_gold_is_complete(self):
        document = json.loads(FIXTURE.read_text(encoding="utf-8"))
        validate_event_classification_contract(document["events"])

    def test_invalid_event_classification_fails_closed(self):
        document = json.loads(FIXTURE.read_text(encoding="utf-8"))
        document["events"][0]["expected"]["classification"] = "SOURCE_RETRACTED_BUT_WRONG"
        with self.assertRaisesRegex(ValueError, "expected.classification is missing or invalid"):
            validate_event_classification_contract(document["events"])


if __name__ == "__main__":
    unittest.main()
