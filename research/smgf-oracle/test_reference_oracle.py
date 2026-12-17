import unittest
from pathlib import Path

from reference_oracle import assess_pair, assess_time_only, evaluate, load_fixtures

FIXTURES = load_fixtures(Path(__file__).with_name("fixtures_v0_1.json"))


class ReferenceOracleTests(unittest.TestCase):
    def test_full_gate_matches_all_synthetic_gold_labels(self):
        report = evaluate(FIXTURES)
        self.assertEqual(report["models"]["B5_full_gate"]["exact_label_accuracy"], 1.0)

    def test_time_only_ablation_false_fuses_coincident_distinct_sources(self):
        case = next(c for c in FIXTURES["cases"] if c["id"] == "coincident_distinct_sources")
        self.assertEqual(assess_time_only(case["a"], case["b"]), "supports_common_cause")
        self.assertEqual(assess_pair(case["a"], case["b"])["verdict"], "distinct_event")

    def test_lineage_ablation_double_counts_derived_artifacts(self):
        case = next(c for c in FIXTURES["cases"] if c["id"] == "derived_artifacts_shared_root")
        self.assertEqual(assess_pair(case["a"], case["b"], use_lineage=False)["verdict"], "supports_common_cause")
        self.assertEqual(assess_pair(case["a"], case["b"])["verdict"], "dependent_evidence")

    def test_partial_lineage_overlap_is_dependent(self):
        case = next(c for c in FIXTURES["cases"] if c["id"] == "partially_shared_lineage")
        self.assertEqual(assess_pair(case["a"], case["b"])["verdict"], "dependent_evidence")

    def test_clock_offset_is_reconciled(self):
        case = next(c for c in FIXTURES["cases"] if c["id"] == "offset_clock_reconciled")
        self.assertEqual(assess_pair(case["a"], case["b"])["verdict"], "supports_common_cause")

    def test_clock_drift_is_reconciled(self):
        case = next(c for c in FIXTURES["cases"] if c["id"] == "drift_clock_reconciled")
        self.assertEqual(assess_pair(case["a"], case["b"])["verdict"], "supports_common_cause")

    def test_clock_uncertainty_only_overlap_abstains(self):
        case = next(c for c in FIXTURES["cases"] if c["id"] == "only_uncertainty_envelopes_overlap")
        self.assertEqual(assess_pair(case["a"], case["b"])["verdict"], "abstain")

    def test_unknown_clock_and_expired_transform_abstain(self):
        for case_id in ("unknown_clock_relationship", "expired_clock_transform"):
            case = next(c for c in FIXTURES["cases"] if c["id"] == case_id)
            self.assertEqual(assess_pair(case["a"], case["b"])["verdict"], "abstain")

    def test_mismatched_frame_and_invalid_calibration_abstain(self):
        for case_id in ("incompatible_coordinate_frames", "invalid_sensor_calibration"):
            case = next(c for c in FIXTURES["cases"] if c["id"] == case_id)
            self.assertEqual(assess_pair(case["a"], case["b"])["verdict"], "abstain")


if __name__ == "__main__":
    unittest.main()
