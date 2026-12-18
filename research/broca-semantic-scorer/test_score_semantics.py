import json
import unittest
from pathlib import Path

from score_semantics import score_dataset, validate_frame, validate_source_group_splits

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

    def test_rejects_argument_roles_that_collide_after_normalization(self):
        frame = dict(DATA["cases"][0]["gold"])
        frame["arguments"] = {"agent": "alice", "AGENT": "bob"}
        with self.assertRaisesRegex(ValueError, "duplicate normalized role"):
            validate_frame(frame, "collision")

    def test_rejects_non_list_tags(self):
        copy = json.loads(json.dumps(DATA))
        copy["cases"][0]["tags"] = "control"
        with self.assertRaisesRegex(ValueError, "tags must be an array"):
            score_dataset(copy)

    def test_rejects_duplicate_tags(self):
        copy = json.loads(json.dumps(DATA))
        copy["cases"][0]["tags"] = ["control", "control"]
        with self.assertRaisesRegex(ValueError, "must not contain duplicates"):
            score_dataset(copy)

    def test_rejects_source_group_leakage_across_splits(self):
        cases = [
            {"id": "train-a", "source_group_id": "scene-1", "split": "train"},
            {"id": "test-a", "source_group_id": "scene-1", "split": "test"},
        ]
        with self.assertRaisesRegex(ValueError, "leaks across splits"):
            validate_source_group_splits(cases)

    def test_accepts_multiple_cases_from_one_group_in_the_same_split(self):
        cases = [
            {"id": "train-a", "source_group_id": "scene-1", "split": "train"},
            {"id": "train-b", "source_group_id": "scene-1", "split": "train"},
            {"id": "test-a", "source_group_id": "scene-2", "split": "test"},
        ]
        result = validate_source_group_splits(cases)
        self.assertEqual(result["source_group_count"], 2)
        self.assertEqual(result["case_count_by_split"], {"test": 1, "train": 2})

    def test_rejects_partial_split_metadata(self):
        cases = [
            {"id": "one", "source_group_id": "scene-1", "split": "train"},
            {"id": "two", "source_group_id": "scene-2"},
        ]
        with self.assertRaisesRegex(ValueError, "split must be supplied for every case"):
            validate_source_group_splits(cases)

    def test_requires_group_ids_when_splits_are_present(self):
        cases = [
            {"id": "one", "source_group_id": "scene-1", "split": "train"},
            {"id": "two", "split": "test"},
        ]
        with self.assertRaisesRegex(ValueError, "source_group_id is required"):
            validate_source_group_splits(cases)

    def test_marks_legacy_suites_as_not_split_checked(self):
        report = score_dataset(DATA)
        self.assertEqual(report["source_group_split_integrity"]["status"], "not_provided")

    def test_case_ids_must_be_unique(self):
        copy = json.loads(json.dumps(DATA))
        copy["cases"].append(copy["cases"][0])
        with self.assertRaises(ValueError):
            score_dataset(copy)


if __name__ == "__main__":
    unittest.main()
