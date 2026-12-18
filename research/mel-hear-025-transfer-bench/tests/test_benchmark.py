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
        self.manifest = generate(self.root)
        self.run = run_for(self.manifest, self.root)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_corpus_generation_is_deterministic(self) -> None:
        first = self.manifest["manifest_sha256"]
        with tempfile.TemporaryDirectory() as other:
            second = generate(Path(other))["manifest_sha256"]
        self.assertEqual(first, second)

    def test_oracle_path_is_exact_on_fixture_decisions(self) -> None:
        report = score_predictions(self.manifest, self.run, self.root)
        oracle = report["by_pathway"]["oracle_stem"]
        self.assertEqual(oracle["selective_risk"], 0.0)
        self.assertEqual(oracle["event_interval_f1"], 1.0)
        self.assertEqual(oracle["exact_occurrence_count_cases"], 4)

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
        self.assertEqual(transfer["matched_known_cases"], 3)
        self.assertEqual(transfer["jointly_decided_cases"], 3)
        self.assertAlmostEqual(transfer["paired_selective_risk_delta_vs_oracle"], 1.0 / 3.0)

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
