import unittest
from pathlib import Path

from reference_oracle import assess_pair, assess_time_only, evaluate, load_fixtures

FIXTURES = load_fixtures(Path(__file__).with_name("fixtures_v0_1.json"))


class ReferenceOracleTests(unittest.TestCase):
    def test_full_gate_matches_both_orthogonal_gold_axes(self):
        report = evaluate(FIXTURES)
        metrics = report["models"]["B5_full_gate"]
        self.assertEqual(metrics["association_accuracy"], 1.0)
        self.assertEqual(metrics["dependence_accuracy"], 1.0)
        self.assertEqual(metrics["joint_accuracy"], 1.0)

    def test_time_only_false_fuses_coincident_spatially_distinct_events(self):
        case = next(c for c in FIXTURES["cases"] if c["id"] == "coincident_distinct_sources")
        self.assertEqual(assess_time_only(case["a"], case["b"])["event_association"], "supports_common_cause")
        self.assertEqual(assess_pair(case["a"], case["b"])["event_association"], "distinct_event")

    def test_lineage_ablation_mistakes_dependent_views_for_independent_sources(self):
        case = next(c for c in FIXTURES["cases"] if c["id"] == "derived_artifacts_shared_root")
        no_lineage = assess_pair(case["a"], case["b"], use_lineage=False)
        full = assess_pair(case["a"], case["b"], use_lineage=True)
        self.assertEqual(no_lineage["evidence_dependence"], "independent")
        self.assertEqual(full["evidence_dependence"], "dependent")
        self.assertEqual(full["event_association"], "supports_common_cause")
        self.assertEqual(full["fusion_policy"], "same_event_views_no_independent_increment")

    def test_partial_shared_lineage_is_dependent_without_erasing_event_association(self):
        case = next(c for c in FIXTURES["cases"] if c["id"] == "partially_shared_lineage")
        result = assess_pair(case["a"], case["b"])
        self.assertEqual(result["event_association"], "supports_common_cause")
        self.assertEqual(result["evidence_dependence"], "dependent")

    def test_clock_offset_is_reconciled(self):
        case = next(c for c in FIXTURES["cases"] if c["id"] == "offset_clock_reconciled")
        self.assertEqual(assess_pair(case["a"], case["b"])["event_association"], "supports_common_cause")

    def test_clock_drift_is_reconciled(self):
        case = next(c for c in FIXTURES["cases"] if c["id"] == "drift_clock_reconciled")
        self.assertEqual(assess_pair(case["a"], case["b"])["event_association"], "supports_common_cause")

    def test_clock_uncertainty_only_overlap_abstains(self):
        case = next(c for c in FIXTURES["cases"] if c["id"] == "only_uncertainty_envelopes_overlap")
        self.assertEqual(assess_pair(case["a"], case["b"])["event_association"], "abstain")

    def test_unknown_clock_and_expired_transform_abstain(self):
        for case_id in ("unknown_clock_relationship", "expired_clock_transform"):
            case = next(c for c in FIXTURES["cases"] if c["id"] == case_id)
            self.assertEqual(assess_pair(case["a"], case["b"])["event_association"], "abstain")

    def test_mismatched_frame_and_invalid_calibration_abstain(self):
        for case_id in ("incompatible_coordinate_frames", "invalid_sensor_calibration"):
            case = next(c for c in FIXTURES["cases"] if c["id"] == case_id)
            self.assertEqual(assess_pair(case["a"], case["b"])["event_association"], "abstain")

    def test_association_and_independence_are_reported_separately(self):
        case = next(c for c in FIXTURES["cases"] if c["id"] == "derived_artifacts_shared_root")
        result = assess_pair(case["a"], case["b"])
        self.assertEqual(result["event_association"], "supports_common_cause")
        self.assertEqual(result["evidence_dependence"], "dependent")
        self.assertNotEqual(result["fusion_policy"], "eligible_independent_corroboration")


if __name__ == "__main__":
    unittest.main()
