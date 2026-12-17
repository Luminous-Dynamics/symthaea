import json
import unittest
from pathlib import Path

from score_semantics import score_dataset, validate_frame

DATA = json.loads(Path(__file__).with_name("cases_v0_1.json").read_text())


class SemanticScorerTests(unittest.TestCase):
    def test_suite_is_12_unique_controlled_cases(self):
        self.assertEqual(len(DATA["cases"]), 12)
        self.assertEqual(len({c["id"] for c in DATA["cases"]}), 12)

    def test_exact_proposition_receives_full_semantic_match(self):
        report = score_dataset(DATA)
        item = next(x for x in report["per_case"] if x["id"] == "exact_match")
        self.assertTrue(item["exact_semantic_match"])

    def test_role_reversal_is_not_exact(self):
        report = score_dataset(DATA)
        item = next(x for x in report["per_case"] if x["id"] == "role_reversal")
        self.assertFalse(item["exact_semantic_match"])
        self.assertGreater(item["false_asserted_slots"], 0)

    def test_role_direction_metric_uses_critical_case_only(self):
        report = score_dataset(DATA)
        self.assertEqual(report["critical_role_direction"]["total"], 1)
        self.assertEqual(report["critical_role_direction"]["accuracy"], 0.0)

    def test_negation_and_modality_are_separate_dimensions(self):
        report = score_dataset(DATA)
        self.assertAlmostEqual(report["semantic_slot_by_field"]["polarity"]["f1"], 11/12)
        self.assertAlmostEqual(report["semantic_slot_by_field"]["modality"]["f1"], 11/12)

    def test_evidence_references_are_scored_separately(self):
        report = score_dataset(DATA)
        self.assertAlmostEqual(report["provenance_ref_match"]["f1"], 10/11)

    def test_missing_and_extra_arguments_are_visible(self):
        report = score_dataset(DATA)
        missing = next(x for x in report["per_case"] if x["id"] == "missing_patient_role")
        extra = next(x for x in report["per_case"] if x["id"] == "extra_patient_claim")
        self.assertGreater(missing["missed_gold_slots"], 0)
        self.assertGreater(extra["false_asserted_slots"], 0)

    def test_invalid_semantic_enum_rejected(self):
        frame = dict(DATA["cases"][0]["gold"])
        frame["polarity"] = "maybe"
        with self.assertRaises(ValueError):
            validate_frame(frame, "bad")

    def test_case_ids_must_be_unique(self):
        copy = json.loads(json.dumps(DATA))
        copy["cases"].append(copy["cases"][0])
        with self.assertRaises(ValueError):
            score_dataset(copy)


if __name__ == "__main__":
    unittest.main()
