import json
import unittest

from audit_ovavel_manifest import git_blob_sha1
from evaluate_ovavel_predictions import evaluate_predictions


def fixture():
    metadata = (
        "split,cls_name,cls_type,vid_name\n"
        "train,cat purring,close,train-1\n"
        "val,cat purring,close,val-1\n"
        "val,goose honking,open,val-2\n"
        "test,cat purring,close,test-1\n"
        "test,goose honking,open,test-2\n"
    ).encode()
    annotations = {
        "train-1": {"category": "cat purring", "label": "[0,0,0,0,0,0,0,0,0,0]"},
        "val-1": {"category": "cat purring", "label": "[1,1,0,0,0,0,0,0,0,0]"},
        "val-2": {"category": "goose honking", "label": "[0,0,0,0,0,0,0,0,0,0]"},
        "test-1": {"category": "cat purring", "label": "[1,1,0,0,0,0,0,0,0,0]"},
        "test-2": {"category": "goose honking", "label": "[0,0,1,1,0,0,0,0,0,0]"},
    }
    annotation_bytes = json.dumps(annotations, sort_keys=True).encode()
    source = {
        "metadata_csv": git_blob_sha1(metadata),
        "annotation_json": git_blob_sha1(annotation_bytes),
    }
    vocab = ["cat purring", "goose honking"]
    predictions = {
        "schema_version": 1,
        "dataset_id": "OV-AVEBench",
        "source_git_blob_sha1": source,
        "model": {
            "name": "fixture-model",
            "version": "0.1",
            "checkpoint_sha256": "a" * 64,
        },
        "candidate_vocab": vocab,
        "predictions": [
            {
                "video_id": "val-1",
                "segment_scores": [0.95, 0.85, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
                "class_scores": {"cat purring": 0.9, "goose honking": 0.2},
            },
            {
                "video_id": "val-2",
                "segment_scores": [0.1] * 10,
                "class_scores": {"cat purring": 0.2, "goose honking": 0.9},
            },
            {
                "video_id": "test-1",
                "segment_scores": [0.96, 0.86, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
                "class_scores": {"cat purring": 0.9, "goose honking": 0.2},
            },
            {
                "video_id": "test-2",
                "segment_scores": [0.1, 0.2, 0.75, 0.85, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
                "class_scores": {"cat purring": 0.8, "goose honking": 0.7},
            },
        ],
    }
    return metadata, annotation_bytes, predictions


def evaluate_unpinned(*args, **kwargs):
    kwargs["enforce_snapshot"] = False
    return evaluate_predictions(*args, **kwargs)


class OVAVEPredictionEvaluatorTests(unittest.TestCase):
    def test_tunes_threshold_only_on_validation_and_reports_test(self):
        metadata, annotations, predictions = fixture()
        report = evaluate_unpinned(
            metadata, annotations, predictions,
            splits=["val", "test"], tune_on_validation=True,
        )
        self.assertEqual(report["threshold"]["selection"]["selection_metric"], "validation_segment_micro_f1")
        self.assertAlmostEqual(report["results"]["val"]["segment_foreground"]["f1"], 1.0)
        self.assertEqual(report["results"]["test"]["videos"], 2)
        self.assertEqual(report["results"]["test"]["class_retrieval"]["top1_accuracy"], 0.5)

    def test_zero_mask_clips_are_not_counted_as_class_retrieval_positives(self):
        metadata, annotations, predictions = fixture()
        report = evaluate_unpinned(metadata, annotations, predictions, threshold=0.8)
        val = report["results"]["val"]
        self.assertEqual(val["zero_mask_analysis"]["videos_with_all_zero_gold_mask"], 1)
        self.assertEqual(val["class_retrieval"]["positive_foreground_videos"], 1)

    def test_open_unseen_and_close_seen_metrics_are_separate(self):
        metadata, annotations, predictions = fixture()
        report = evaluate_unpinned(metadata, annotations, predictions, threshold=0.8)
        visibility = report["results"]["test"]["class_retrieval"]["top1_accuracy_by_visibility"]
        self.assertEqual(visibility["close_seen"]["videos"], 1)
        self.assertEqual(visibility["open_unseen"]["videos"], 1)

    def test_rejects_missing_prediction_video(self):
        metadata, annotations, predictions = fixture()
        predictions["predictions"].pop()
        with self.assertRaisesRegex(ValueError, "missing=1"):
            evaluate_unpinned(metadata, annotations, predictions, threshold=0.8)

    def test_rejects_prediction_from_outside_requested_splits(self):
        metadata, annotations, predictions = fixture()
        predictions["predictions"].append({
            "video_id": "train-1",
            "segment_scores": [0.0] * 10,
            "class_scores": {"cat purring": 1.0, "goose honking": 0.0},
        })
        with self.assertRaisesRegex(ValueError, "outside requested evaluation splits"):
            evaluate_unpinned(metadata, annotations, predictions, threshold=0.8)

    def test_rejects_stale_source_manifest_digest(self):
        metadata, annotations, predictions = fixture()
        predictions["source_git_blob_sha1"]["metadata_csv"] = "0" * 40
        with self.assertRaisesRegex(ValueError, "does not match"):
            evaluate_unpinned(metadata, annotations, predictions, threshold=0.8)

    def test_rejects_incomplete_candidate_vocabulary(self):
        metadata, annotations, predictions = fixture()
        predictions["candidate_vocab"].pop()
        with self.assertRaisesRegex(ValueError, "exactly equal"):
            evaluate_unpinned(metadata, annotations, predictions, threshold=0.8)

    def test_rejects_incomplete_class_scores(self):
        metadata, annotations, predictions = fixture()
        predictions["predictions"][0]["class_scores"].pop("goose honking")
        with self.assertRaisesRegex(ValueError, "exactly the pinned candidate vocabulary"):
            evaluate_unpinned(metadata, annotations, predictions, threshold=0.8)

    def test_rejects_nonfinite_or_out_of_range_segment_scores(self):
        metadata, annotations, predictions = fixture()
        predictions["predictions"][0]["segment_scores"][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "must be finite"):
            evaluate_unpinned(metadata, annotations, predictions, threshold=0.8)
        metadata, annotations, predictions = fixture()
        predictions["predictions"][0]["segment_scores"][0] = 1.1
        with self.assertRaisesRegex(ValueError, r"in \[0, 1\]"):
            evaluate_unpinned(metadata, annotations, predictions, threshold=0.8)

    def test_rejects_wrong_segment_count(self):
        metadata, annotations, predictions = fixture()
        predictions["predictions"][0]["segment_scores"].pop()
        with self.assertRaisesRegex(ValueError, "exactly 10"):
            evaluate_unpinned(metadata, annotations, predictions, threshold=0.8)

    def test_rejects_duplicate_prediction_ids(self):
        metadata, annotations, predictions = fixture()
        predictions["predictions"].append(dict(predictions["predictions"][0]))
        with self.assertRaisesRegex(ValueError, "duplicate prediction"):
            evaluate_unpinned(metadata, annotations, predictions, threshold=0.8)

    def test_requires_validation_for_threshold_tuning(self):
        metadata, annotations, predictions = fixture()
        with self.assertRaisesRegex(ValueError, "validation split must be included"):
            evaluate_unpinned(
                metadata, annotations, predictions,
                splits=["test"], tune_on_validation=True,
            )

    def test_fixed_threshold_and_tuning_are_mutually_exclusive(self):
        metadata, annotations, predictions = fixture()
        with self.assertRaisesRegex(ValueError, "not both"):
            evaluate_unpinned(
                metadata, annotations, predictions,
                threshold=0.5, tune_on_validation=True,
            )

    def test_requires_explicit_threshold_policy(self):
        metadata, annotations, predictions = fixture()
        with self.assertRaisesRegex(ValueError, "required"):
            evaluate_unpinned(metadata, annotations, predictions)

    def test_rejects_attempt_to_score_training_split(self):
        metadata, annotations, predictions = fixture()
        with self.assertRaisesRegex(ValueError, "only val and test"):
            evaluate_unpinned(
                metadata, annotations, predictions,
                splits=["train"], threshold=0.8,
            )

    def test_unpinned_manifests_are_rejected_by_default(self):
        metadata, annotations, predictions = fixture()
        with self.assertRaisesRegex(ValueError, "do not match the pinned OV-AVEL snapshot"):
            evaluate_predictions(metadata, annotations, predictions, threshold=0.8)

    def test_false_foreground_on_all_zero_mask_is_reported(self):
        metadata, annotations, predictions = fixture()
        predictions["predictions"][1]["segment_scores"][0] = 0.95
        report = evaluate_unpinned(metadata, annotations, predictions, threshold=0.8)
        zero_mask = report["results"]["val"]["zero_mask_analysis"]
        self.assertEqual(zero_mask["videos_with_all_zero_gold_mask"], 1)
        self.assertEqual(zero_mask["false_foreground_predictions_on_all_zero_masks"], 1)
        self.assertEqual(zero_mask["false_foreground_rate_on_all_zero_masks"], 1.0)

    def test_threshold_selected_on_validation_is_invariant_to_test_score_changes(self):
        metadata, annotations, predictions = fixture()
        first = evaluate_unpinned(
            metadata, annotations, predictions,
            splits=["val", "test"], tune_on_validation=True,
        )
        changed = json.loads(json.dumps(predictions))
        for row in changed["predictions"]:
            if row["video_id"].startswith("test"):
                row["segment_scores"] = [0.99] * 10
        second = evaluate_unpinned(
            metadata, annotations, changed,
            splits=["val", "test"], tune_on_validation=True,
        )
        self.assertEqual(first["threshold"]["value"], second["threshold"]["value"])


if __name__ == "__main__":
    unittest.main()
