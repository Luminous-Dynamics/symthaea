from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from generate import generate
from score import PATHWAYS, RUN_SCHEMA, manifest_digest, maximum_matching_iou, score_predictions
from attach_estimate import attach


def run_for(manifest: dict, root: Path) -> dict:
    predictions = []
    for case in manifest["cases"]:
        for pathway in PATHWAYS:
            ref = case["reference"][pathway]
            artifact = case["artifacts"][pathway]
            decision = ref["status"] if ref["status"] in ("present", "absent") else "ambiguous"
            predictions.append({
                "case_id": case["case_id"],
                "pathway": pathway,
                "analysis_audio_sha256": artifact["sha256"],
                "decision": decision,
                "confidence_ppm": 990_000,
                "intervals_samples": ref["intervals_samples"],
            })
    return {
        "schema_version": RUN_SCHEMA,
        "manifest_sha256": manifest["manifest_sha256"],
        "system_id": "1" * 64,
        "model_sha256": "2" * 64,
        "configuration_sha256": "3" * 64,
        "predictions": predictions,
    }


class MelHear025Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.manifest = generate(self.root, include_multitarget=True)
        self.run = run_for(self.manifest, self.root)

    def tearDown(self) -> None:
        self.tmp.cleanup()


    def test_original_v0_1_manifest_and_demo_report_remain_frozen(self) -> None:
        legacy_root = self.root / "legacy-v0-1"
        manifest = generate(legacy_root)
        reference_manifest = json.loads(
            (ROOT / "fixtures" / "reference-manifest-v0.1.json").read_text()
        )
        self.assertEqual(manifest, reference_manifest)

        predictions = json.loads(
            (ROOT / "fixtures" / "demo-predictions-synthetic-proxy-v0.1.json").read_text()
        )
        expected_report = json.loads(
            (ROOT / "fixtures" / "demo-score-report-synthetic-proxy-v0.1.json").read_text()
        )
        report = score_predictions(manifest, predictions, legacy_root)
        self.assertEqual(report, expected_report)

    def test_corpus_generation_is_deterministic(self) -> None:
        first = self.manifest["manifest_sha256"]
        with tempfile.TemporaryDirectory() as other:
            second = generate(Path(other), include_multitarget=True)["manifest_sha256"]
        self.assertEqual(first, second)

    def test_oracle_path_is_exact_on_fixture_decisions(self) -> None:
        report = score_predictions(self.manifest, self.run, self.root)
        oracle = report["by_pathway"]["oracle_stem"]
        self.assertEqual(oracle["selective_risk"], 0.0)
        self.assertEqual(oracle["event_interval_f1"], 1.0)
        self.assertEqual(oracle["exact_occurrence_count_cases"], 16)

    def test_ambiguous_case_must_not_be_called_present_or_absent(self) -> None:
        bad = json.loads(json.dumps(self.run))
        case = next(c for c in self.manifest["cases"] if c["case_id"] == "MEL025-004")
        item = next(p for p in bad["predictions"] if p["case_id"] == case["case_id"] and p["pathway"] == "mixture")
        item["decision"] = "present"
        report = score_predictions(self.manifest, bad, self.root)
        self.assertEqual(report["by_pathway"]["mixture"]["false_unique_on_ambiguous_or_not_estimable"], 1)

    def test_wrong_audio_digest_rejects(self) -> None:
        bad = json.loads(json.dumps(self.run))
        bad["predictions"][0]["analysis_audio_sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "audio binding mismatch"):
            score_predictions(self.manifest, bad, self.root)

    def test_duplicate_prediction_rejects(self) -> None:
        bad = json.loads(json.dumps(self.run))
        bad["predictions"].append(bad["predictions"][0])
        with self.assertRaisesRegex(ValueError, "duplicate prediction"):
            score_predictions(self.manifest, bad, self.root)

    def test_incomplete_prediction_matrix_rejects(self) -> None:
        bad = json.loads(json.dumps(self.run))
        bad["predictions"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete prediction matrix"):
            score_predictions(self.manifest, bad, self.root)

    def test_corrupted_artifact_rejects(self) -> None:
        artifact = self.manifest["cases"][0]["artifacts"]["mixture"]["path"]
        p = self.root / artifact
        p.write_bytes(p.read_bytes() + b"x")
        with self.assertRaisesRegex(ValueError, "audio digest mismatch"):
            score_predictions(self.manifest, self.run, self.root)

    def test_corrupted_distractor_artifact_also_rejects(self) -> None:
        artifact = self.manifest["cases"][0]["artifacts"]["distractor_stem"]["path"]
        p = self.root / artifact
        p.write_bytes(p.read_bytes() + b"x")
        with self.assertRaisesRegex(ValueError, "audio digest mismatch"):
            score_predictions(self.manifest, self.run, self.root)

    def test_unknown_prediction_field_rejects(self) -> None:
        bad = json.loads(json.dumps(self.run))
        bad["predictions"][0]["unverified_claim"] = True
        with self.assertRaisesRegex(ValueError, "unknown fields"):
            score_predictions(self.manifest, bad, self.root)

    def test_event_omission_increases_temporal_recall_error(self) -> None:
        bad = json.loads(json.dumps(self.run))
        item = next(p for p in bad["predictions"] if p["case_id"] == "MEL025-003" and p["pathway"] == "estimated_stem")
        item["intervals_samples"] = item["intervals_samples"][:1]
        report = score_predictions(self.manifest, bad, self.root)
        self.assertLess(report["by_pathway"]["estimated_stem"]["event_interval_recall"], 1.0)

    def test_high_si_sdr_does_not_establish_source_identity(self) -> None:
        report = score_predictions(self.manifest, self.run, self.root)
        case_id = "MEL025-004"
        value = report["separator_signal_metrics"]["estimated_stem_si_sdr_db_by_case"][case_id]
        reference = next(c for c in self.manifest["cases"] if c["case_id"] == case_id)
        self.assertGreater(value, 60.0)
        self.assertEqual(reference["reference"]["estimated_stem"]["status"], "ambiguous")

    def test_wrong_manifest_rejects(self) -> None:
        bad = json.loads(json.dumps(self.run))
        bad["manifest_sha256"] = "e" * 64
        with self.assertRaisesRegex(ValueError, "different manifest"):
            score_predictions(self.manifest, bad, self.root)

    def test_estimated_stem_lineage_must_match_exact_mixture(self) -> None:
        bad = json.loads(json.dumps(self.manifest))
        bad["cases"][0]["artifacts"]["estimated_stem"]["input_mixture_sha256"] = "f" * 64
        bad["manifest_sha256"] = manifest_digest(bad)
        with self.assertRaisesRegex(ValueError, "lineage mismatch"):
            score_predictions(bad, self.run, self.root)

    def test_transfer_penalty_uses_same_known_cases(self) -> None:
        bad = json.loads(json.dumps(self.run))
        item = next(p for p in bad["predictions"] if p["case_id"] == "MEL025-002" and p["pathway"] == "estimated_stem")
        item["decision"] = "present"  # target is absent; proxy leaked distractor
        report = score_predictions(self.manifest, bad, self.root)
        transfer = report["transfer_penalty_vs_oracle"]["estimated_stem"]
        self.assertEqual(transfer["matched_known_cases"], 13)
        self.assertEqual(transfer["jointly_decided_cases"], 13)
        self.assertAlmostEqual(transfer["paired_selective_risk_delta_vs_oracle"], 1.0 / 13.0)

    def test_external_separator_stem_can_be_attached_with_lineage(self) -> None:
        source_estimate = self.root / self.manifest["cases"][0]["artifacts"]["estimated_stem"]["path"]
        output_manifest = self.root / "external-manifest.json"
        updated = attach(
            self.root / "manifest.json", "MEL025-001", source_estimate,
            "MEL025-001.external-estimate.wav", "a" * 64, "b" * 64, "c" * 64,
            output_manifest,
        )
        artifact = updated["cases"][0]["artifacts"]["estimated_stem"]
        self.assertEqual(artifact["provenance_kind"], "external_separator")
        self.assertEqual(artifact["input_mixture_sha256"], updated["cases"][0]["artifacts"]["mixture"]["sha256"])
        changed_run = run_for(updated, self.root)
        score_predictions(updated, changed_run, self.root)

    def test_overconfident_wrong_decision_worsens_calibration(self) -> None:
        bad = json.loads(json.dumps(self.run))
        item = next(p for p in bad["predictions"] if p["case_id"] == "MEL025-002" and p["pathway"] == "estimated_stem")
        item["decision"] = "present"
        item["confidence_ppm"] = 990_000
        report = score_predictions(self.manifest, bad, self.root)
        metrics = report["by_pathway"]["estimated_stem"]
        self.assertGreater(metrics["decision_confidence_brier"], 0.0)
        self.assertGreater(metrics["decision_confidence_ece_10_bins"], 0.0)

    def test_high_confidence_unique_claim_on_ambiguous_case_is_counted(self) -> None:
        bad = json.loads(json.dumps(self.run))
        item = next(p for p in bad["predictions"] if p["case_id"] == "MEL025-004" and p["pathway"] == "mixture")
        item["decision"] = "present"
        item["confidence_ppm"] = 999_000
        report = score_predictions(self.manifest, bad, self.root)
        metrics = report["by_pathway"]["mixture"]
        self.assertEqual(metrics["false_unique_on_ambiguous_or_not_estimable"], 1)
        self.assertEqual(metrics["high_confidence_false_unique_at_0_90"], 1)

    def test_interval_matching_maximizes_iou_after_cardinality(self) -> None:
        # Both pairings have cardinality two. The augmenting-path matcher used
        # to take the crossed assignment (0.75 + 0.75) after visiting P1 first.
        # The correct secondary objective chooses the direct assignment
        # (100/110 + 100/110) without changing maximum cardinality.
        truth = [[0, 100], [20, 120]]
        predicted = [[0, 110], [10, 120]]
        matched = maximum_matching_iou(truth, predicted, 0.5)
        self.assertEqual(len(matched), 2)
        self.assertAlmostEqual(sum(matched), 2.0 * (100.0 / 110.0))
        self.assertGreater(sum(matched), 1.5)

    def test_invalid_iou_threshold_rejects(self) -> None:
        with self.assertRaisesRegex(ValueError, "within"):
            score_predictions(self.manifest, self.run, self.root, iou_threshold=1.01)


    def test_twelve_target_outputs_share_one_mixture_and_source_group(self) -> None:
        multi = [
            case for case in self.manifest["cases"]
            if case["case_id"].startswith("MEL025-12T-")
        ]
        self.assertEqual(len(multi), 12)
        self.assertEqual(
            len({case["artifacts"]["mixture"]["sha256"] for case in multi}),
            1,
        )
        self.assertEqual(
            len({case["artifacts"]["mixture"]["path"] for case in multi}),
            1,
        )
        self.assertEqual(
            {case["source_group_id"] for case in multi},
            {"master-MEL025-12TARGET-SHARED-MIXTURE"},
        )
        self.assertEqual(
            len({case["query"]["target_role"] for case in multi}),
            12,
        )

    def test_report_exposes_source_group_clustering(self) -> None:
        report = score_predictions(self.manifest, self.run, self.root)
        cohort = report["cohort_characteristics"]
        self.assertEqual(cohort["case_count"], 16)
        self.assertEqual(cohort["unique_source_group_count"], 5)
        self.assertEqual(cohort["maximum_cases_per_source_group"], 12)
        self.assertEqual(
            cohort["source_group_case_counts"]["master-MEL025-12TARGET-SHARED-MIXTURE"],
            12,
        )
        self.assertIn("not independent recordings", cohort["claim_boundary"])

    def test_co_linear_12_target_pair_stays_ambiguous_despite_high_si_sdr(self) -> None:
        report = score_predictions(self.manifest, self.run, self.root)
        for case_id in ("MEL025-12T-001", "MEL025-12T-002"):
            case = next(c for c in self.manifest["cases"] if c["case_id"] == case_id)
            self.assertEqual(case["reference"]["mixture"]["status"], "ambiguous")
            self.assertEqual(case["reference"]["estimated_stem"]["status"], "ambiguous")
            self.assertGreater(
                report["separator_signal_metrics"]["estimated_stem_si_sdr_db_by_case"][case_id],
                60.0,
            )
        self.assertEqual(
            report["by_pathway"]["estimated_stem"]["false_unique_on_ambiguous_or_not_estimable"],
            0,
        )

    def test_12_target_repeated_event_loss_appears_in_paired_event_transfer(self) -> None:
        bad = json.loads(json.dumps(self.run))
        item = next(
            p for p in bad["predictions"]
            if p["case_id"] == "MEL025-12T-007"
            and p["pathway"] == "estimated_stem"
        )
        self.assertEqual(len(item["intervals_samples"]), 2)
        item["intervals_samples"] = item["intervals_samples"][:1]
        report = score_predictions(self.manifest, bad, self.root)
        transfer = report["transfer_penalty_vs_oracle"]["estimated_stem"]
        self.assertLess(transfer["paired_event_recall_delta_vs_oracle"], 0.0)



    def test_multi_target_output_set_rejects_mixture_digest_substitution(self) -> None:
        bad = json.loads(json.dumps(self.manifest))
        target_cases = [
            case for case in bad["cases"]
            if case["case_id"].startswith("MEL025-12T-")
        ]
        original_mixture = next(
            case for case in bad["cases"] if case["case_id"] == "MEL025-001"
        )["artifacts"]["mixture"]
        target_cases[1]["artifacts"]["mixture"] = dict(original_mixture)
        bad["manifest_sha256"] = manifest_digest(bad)
        with self.assertRaisesRegex(ValueError, "output-set mixture digest mismatch"):
            score_predictions(bad, self.run, self.root)

    def test_multi_target_output_set_rejects_duplicate_target_role(self) -> None:
        bad = json.loads(json.dumps(self.manifest))
        target_cases = [
            case for case in bad["cases"]
            if case["case_id"].startswith("MEL025-12T-")
        ]
        target_cases[1]["query"]["target_role"] = target_cases[0]["query"]["target_role"]
        bad["manifest_sha256"] = manifest_digest(bad)
        with self.assertRaisesRegex(ValueError, "duplicate target role in output set"):
            score_predictions(bad, self.run, self.root)



    def test_multi_target_output_set_rejects_missing_role(self) -> None:
        bad = json.loads(json.dumps(self.manifest))
        bad["cases"] = [
            case for case in bad["cases"]
            if case["case_id"] != "MEL025-12T-012"
        ]
        bad["manifest_sha256"] = manifest_digest(bad)
        with self.assertRaisesRegex(ValueError, "output-set target count incomplete"):
            score_predictions(bad, self.run, self.root)

    def test_multi_target_output_set_rejects_changed_expected_role_map(self) -> None:
        bad = json.loads(json.dumps(self.manifest))
        target_cases = [
            case for case in bad["cases"]
            if case["case_id"].startswith("MEL025-12T-")
        ]
        target_cases[1]["query"]["output_set_expected_target_roles"] = [
            role for role in target_cases[1]["query"]["output_set_expected_target_roles"]
            if role != target_cases[0]["query"]["target_role"]
        ]
        bad["manifest_sha256"] = manifest_digest(bad)
        with self.assertRaisesRegex(ValueError, "invalid output-set identity"):
            score_predictions(bad, self.run, self.root)



    def test_multi_master_mode_emits_twelve_complete_distinct_source_groups(self) -> None:
        multi_root = self.root / "multi-master"
        manifest = generate(multi_root, include_multi_master=True)
        multi_cases = [
            case for case in manifest["cases"]
            if case["case_id"].startswith("MEL025-12T-")
        ]
        self.assertEqual(len(multi_cases), 144)
        output_sets: dict[str, list[dict]] = {}
        for case in multi_cases:
            output_sets.setdefault(case["query"]["output_set_id"], []).append(case)
        self.assertEqual(len(output_sets), 12)
        mixture_digests = set()
        source_groups = set()
        for output_set_id, cases in output_sets.items():
            self.assertEqual(len(cases), 12, output_set_id)
            self.assertEqual(len({c["query"]["target_role"] for c in cases}), 12)
            self.assertEqual(len({c["source_group_id"] for c in cases}), 1)
            self.assertEqual(len({c["artifacts"]["mixture"]["sha256"] for c in cases}), 1)
            source_groups.add(cases[0]["source_group_id"])
            mixture_digests.add(cases[0]["artifacts"]["mixture"]["sha256"])
        self.assertEqual(len(source_groups), 12)
        self.assertEqual(len(mixture_digests), 12)

        report = score_predictions(manifest, run_for(manifest, multi_root), multi_root)
        cohort = report["cohort_characteristics"]
        self.assertEqual(cohort["case_count"], 148)
        self.assertEqual(cohort["unique_source_group_count"], 16)
        self.assertEqual(cohort["maximum_cases_per_source_group"], 12)
        self.assertEqual(
            sum(1 for key in cohort["source_group_case_counts"] if key.startswith("master-MEL025-12TARGET-")),
            12,
        )

    def test_multi_master_options_are_mutually_exclusive(self) -> None:
        with self.assertRaisesRegex(ValueError, "select either"):
            generate(self.root / "invalid-options", include_multitarget=True, include_multi_master=True)



if __name__ == "__main__":
    unittest.main(verbosity=2)
