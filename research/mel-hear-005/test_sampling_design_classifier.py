#!/usr/bin/env python3
"""Stdlib tests for the MEL-HEAR-005 structural sampling classifier."""
from __future__ import annotations

import copy
import unittest

from classify_sampling_design import PANEL_SCHEMA, classify_panel

DIGEST = "a" * 64


def panel(records):
    return {
        "schema": PANEL_SCHEMA,
        "study_id": "synthetic-study",
        "sampling_frame_sha256": DIGEST,
        "records": records,
    }


def record(record_id, work, performers, session, ensemble=None):
    return {
        "record_id": record_id,
        "source_work_id": work,
        "performer_ids": performers,
        "session_id": session,
        "ensemble_id": ensemble,
    }


class SamplingDesignClassifierTests(unittest.TestCase):
    def test_work_disjoint_panel_is_only_a_conditional_candidate(self):
        result = classify_panel(panel([
            record("r1", "w1", ["p1"], "s1"),
            record("r2", "w1", ["p2"], "s2"),
            record("r3", "w2", ["p3"], "s3"),
            record("r4", "w2", ["p4"], "s4"),
        ]))
        self.assertEqual(result["design_class"], "WorkDisjointIndependentClusters")
        self.assertFalse(result["population_interval_eligible"])
        self.assertIn("candidate only", result["candidate_inference_profile"])

    def test_repeated_sessions_nested_within_work_are_classified(self):
        result = classify_panel(panel([
            record("r1", "w1", ["p1"], "s1"),
            record("r2", "w1", ["p1"], "s2"),
            record("r3", "w2", ["p2"], "s3"),
            record("r4", "w2", ["p2"], "s4"),
        ]))
        self.assertEqual(result["design_class"], "NestedSessionsWithinWork")

    def test_performer_reappearing_across_works_is_crossed(self):
        result = classify_panel(panel([
            record("r1", "w1", ["p1"], "s1"),
            record("r2", "w2", ["p1"], "s2"),
            record("r3", "w2", ["p2"], "s3"),
        ]))
        self.assertEqual(result["design_class"], "CrossedWorkPerformer")

    def test_session_shared_across_works_requires_additional_axis(self):
        result = classify_panel(panel([
            record("r1", "w1", ["p1"], "shared-session"),
            record("r2", "w2", ["p2"], "shared-session"),
        ]))
        self.assertEqual(result["design_class"], "CrossedAdditionalSessionAxis")

    def test_crossed_performer_and_session_axes_are_not_collapsed(self):
        result = classify_panel(panel([
            record("r1", "w1", ["p1"], "shared-session"),
            record("r2", "w2", ["p1"], "shared-session"),
            record("r3", "w2", ["p2"], "s3"),
        ]))
        self.assertEqual(
            result["design_class"], "CrossedWorkPerformerAndSession"
        )
        self.assertIn("descriptive-only", result["candidate_inference_profile"])

    def test_same_ensemble_across_works_is_a_crossed_axis(self):
        result = classify_panel(panel([
            record("r1", "w1", ["p1"], "s1", "ensemble-a"),
            record("r2", "w2", ["p2"], "s2", "ensemble-a"),
        ]))
        self.assertEqual(result["design_class"], "CrossedEnsembleAxis")
        self.assertFalse(result["population_interval_eligible"])

    def test_multiple_shared_axes_are_not_collapsed_to_two_way(self):
        result = classify_panel(panel([
            record("r1", "w1", ["p1"], "shared-session", "ensemble-a"),
            record("r2", "w2", ["p1"], "shared-session", "ensemble-a"),
            record("r3", "w2", ["p2"], "s3", "ensemble-a"),
        ]))
        self.assertEqual(result["design_class"], "CrossedAdditionalAxes")
        self.assertIn("descriptive-only", result["candidate_inference_profile"])

    def test_ensemble_membership_is_not_duplicated_into_independent_rows(self):
        result = classify_panel(panel([
            record("r1", "w1", ["p1", "p2"], "s1", "ensemble-1"),
            record("r2", "w2", ["p3"], "s2", None),
        ]))
        self.assertEqual(result["design_class"], "EnsembleOrMultiPerformerMembership")
        self.assertIn("descriptive-only", result["candidate_inference_profile"])

    def test_missing_session_is_descriptive_only(self):
        result = classify_panel(panel([
            record("r1", "w1", ["p1"], None),
        ]))
        self.assertEqual(result["design_class"], "InsufficientlyIdentified")

    def test_duplicate_record_identifier_is_rejected(self):
        result = classify_panel(panel([
            record("same", "w1", ["p1"], "s1"),
            record("same", "w2", ["p2"], "s2"),
        ]))
        self.assertEqual(result["design_class"], "InsufficientlyIdentified")
        self.assertTrue(any("duplicate record_id" in x for x in result["reasons"]))

    def test_row_order_does_not_change_design_identity(self):
        value = panel([
            record("r1", "w1", ["p2", "p1"], "s1"),
            record("r2", "w2", ["p3"], "s2"),
        ])
        reversed_value = copy.deepcopy(value)
        reversed_value["records"].reverse()
        self.assertEqual(
            classify_panel(value)["design_identity_sha256"],
            classify_panel(reversed_value)["design_identity_sha256"],
        )

    def test_digest_shape_does_not_authorize_population_inference(self):
        result = classify_panel(panel([
            record("r1", "w1", ["p1"], "s1"),
            record("r2", "w2", ["p2"], "s2"),
        ]))
        self.assertFalse(result["population_interval_eligible"])
        self.assertIn("do not authenticate", result["claim_ceiling"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
