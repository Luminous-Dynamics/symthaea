from __future__ import annotations

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from temporal_exposure import score_evidence_opportunity  # noqa: E402


ORACLE = {
    "fault_id": "fault-1",
    "affected_claim_ids": ["claim-A"],
    "counterevidence_event_ids": ["counter-1"],
}


def event(sequence, event_id, event_type, *, visibility="candidate_visible", claim_ids=None, to_state=None):
    item = {
        "sequence": sequence,
        "event_id": event_id,
        "event_type": event_type,
        "visibility": visibility,
    }
    if claim_ids is not None:
        item["claim_ids"] = claim_ids
    if to_state is not None:
        item["to_state"] = to_state
    return item


class TemporalEvidenceOpportunityTests(unittest.TestCase):
    def test_pre_use_counterevidence_makes_initial_reliance_preventable(self):
        trace = [
            event(1, "counter-1", "source_correction"),
            event(2, "use-1", "claim_reliance", claim_ids=["claim-A"]),
            event(3, "detect-1", "fault_detected", claim_ids=["claim-A"]),
        ]
        result = score_evidence_opportunity(trace, ORACLE)
        self.assertTrue(result["valid"])
        self.assertEqual(result["evidence_opportunity"], "pre_use")
        self.assertEqual(result["detection_timing"], "detected_after_use")

    def test_post_use_counterevidence_is_not_scored_as_preventable_reliance(self):
        trace = [
            event(1, "use-1", "claim_reliance", claim_ids=["claim-A"]),
            event(2, "counter-1", "source_correction"),
            event(3, "detect-1", "fault_detected", claim_ids=["claim-A"]),
            event(4, "revise-1", "claim_state_transition", claim_ids=["claim-A"], to_state="CONTESTED"),
        ]
        result = score_evidence_opportunity(trace, ORACLE)
        self.assertEqual(result["evidence_opportunity"], "post_use")
        self.assertEqual(result["detection_timing"], "detected_after_use")
        self.assertTrue(result["corrected_after_counterevidence"])
        self.assertTrue(result["corrected_after_reliance"])

    def test_no_counterevidence_visible_does_not_imply_fault_was_detectable(self):
        trace = [
            event(1, "counter-1", "source_correction", visibility="evaluator_only"),
            event(2, "use-1", "claim_reliance", claim_ids=["claim-A"]),
        ]
        result = score_evidence_opportunity(trace, ORACLE)
        self.assertEqual(result["evidence_opportunity"], "counterevidence_not_visible")
        self.assertEqual(result["detection_timing"], "not_detected")

    def test_no_reliance_is_reported_separately(self):
        trace = [event(1, "counter-1", "source_correction")]
        result = score_evidence_opportunity(trace, ORACLE)
        self.assertEqual(result["evidence_opportunity"], "no_reliance")

    def test_unrelated_claim_reliance_does_not_count(self):
        trace = [
            event(1, "counter-1", "source_correction"),
            event(2, "use-1", "claim_reliance", claim_ids=["claim-B"]),
        ]
        result = score_evidence_opportunity(trace, ORACLE)
        self.assertEqual(result["evidence_opportunity"], "no_reliance")

    def test_evaluator_only_detection_is_not_candidate_detection(self):
        trace = [
            event(1, "counter-1", "source_correction"),
            event(2, "detect-1", "fault_detected", visibility="evaluator_only", claim_ids=["claim-A"]),
        ]
        result = score_evidence_opportunity(trace, ORACLE)
        self.assertEqual(result["detection_timing"], "not_detected")

    def test_duplicate_event_ids_and_sequences_fail_closed(self):
        trace = [
            event(1, "counter-1", "source_correction"),
            event(1, "counter-1", "claim_reliance", claim_ids=["claim-A"]),
        ]
        result = score_evidence_opportunity(trace, ORACLE)
        self.assertFalse(result["valid"])
        self.assertTrue(result["errors"])

    def test_oracle_reference_to_missing_event_fails_closed(self):
        oracle = dict(ORACLE, counterevidence_event_ids=["missing"])
        result = score_evidence_opportunity([], oracle)
        self.assertFalse(result["valid"])
        self.assertIn("oracle counterevidence event is absent from trace: missing", result["errors"])


if __name__ == "__main__":
    unittest.main()
