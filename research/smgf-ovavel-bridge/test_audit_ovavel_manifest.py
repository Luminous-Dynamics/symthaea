import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from audit_ovavel_manifest import audit_manifest, git_blob_sha1


def fixtures():
    rows = [
        {"split": "train", "cls_name": "bird chirping", "cls_type": "close", "vid_name": "v1"},
        {"split": "val", "cls_name": "bird chirping", "cls_type": "close", "vid_name": "v2"},
        {"split": "val", "cls_name": "goose honking", "cls_type": "open", "vid_name": "v3"},
        {"split": "test", "cls_name": "goose honking", "cls_type": "open", "vid_name": "v4"},
    ]
    out = []
    for row in rows:
        out.append(",".join(row[k] for k in ("split", "cls_name", "cls_type", "vid_name")))
    meta = ("split,cls_name,cls_type,vid_name\n" + "\n".join(out) + "\n").encode()
    annotations = {
        "v1": {"category": "bird chirping", "label": "[0, 1, 1, 0, 0, 0, 0, 0, 0, 0]"},
        "v2": {"category": "bird chirping", "label": "[0, 0, 0, 0, 0, 0, 0, 0, 0, 0]"},
        "v3": {"category": "goose honking", "label": "[1, 1, 1, 1, 1, 1, 1, 1, 1, 1]"},
        "v4": {"category": "goose honking", "label": "[0, 0, 0, 0, 0, 0, 0, 0, 0, 0]"},
    }
    return meta, json.dumps(annotations, sort_keys=True).encode()


class ManifestAuditTests(unittest.TestCase):
    def test_validates_exact_join_splits_and_segment_counts(self):
        meta, annotations = fixtures()
        result = audit_manifest(meta, annotations, enforce_snapshot=False)
        manifest = result["manifest"]
        self.assertEqual(manifest["metadata_records"], 4)
        self.assertEqual(manifest["annotation_records"], 4)
        self.assertEqual(manifest["unique_video_ids"], 4)
        self.assertEqual(manifest["class_count"], 2)
        self.assertEqual(manifest["classes_by_type"], {"close_seen": 1, "open_unseen": 1})
        self.assertEqual(manifest["positive_joint_foreground_segments"], 12)
        self.assertEqual(manifest["videos_with_all_zero_joint_foreground_mask"], 2)
        self.assertEqual(manifest["split_summary"]["val"]["open_unseen_videos"], 1)

    def test_source_git_blob_sha_uses_git_header(self):
        content = b"sample\n"
        expected = hashlib.sha1(b"blob 7\0sample\n").hexdigest()
        self.assertEqual(git_blob_sha1(content), expected)

    def test_rejects_duplicate_metadata_video_ids(self):
        meta, annotations = fixtures()
        duplicated = meta + b"train,bird chirping,close,v1\n"
        with self.assertRaisesRegex(ValueError, "duplicate video ID"):
            audit_manifest(duplicated, annotations, enforce_snapshot=False)

    def test_rejects_missing_annotation_ids(self):
        meta, annotations = fixtures()
        parsed = json.loads(annotations)
        del parsed["v4"]
        with self.assertRaisesRegex(ValueError, "IDs must match exactly"):
            audit_manifest(meta, json.dumps(parsed).encode(), enforce_snapshot=False)

    def test_rejects_extra_annotation_ids(self):
        meta, annotations = fixtures()
        parsed = json.loads(annotations)
        parsed["extra"] = {"category": "bird chirping", "label": "[0,0,0,0,0,0,0,0,0,0]"}
        with self.assertRaisesRegex(ValueError, "IDs must match exactly"):
            audit_manifest(meta, json.dumps(parsed).encode(), enforce_snapshot=False)

    def test_rejects_category_mismatch(self):
        meta, annotations = fixtures()
        parsed = json.loads(annotations)
        parsed["v2"]["category"] = "goose honking"
        with self.assertRaisesRegex(ValueError, "category does not match"):
            audit_manifest(meta, json.dumps(parsed).encode(), enforce_snapshot=False)

    def test_rejects_non_binary_or_wrong_length_masks(self):
        meta, annotations = fixtures()
        parsed = json.loads(annotations)
        parsed["v2"]["label"] = "[0, 1, 2]"
        with self.assertRaisesRegex(ValueError, "exactly 10 segments"):
            audit_manifest(meta, json.dumps(parsed).encode(), enforce_snapshot=False)
        parsed["v2"]["label"] = "[0, 1, 2, 0, 0, 0, 0, 0, 0, 0]"
        with self.assertRaisesRegex(ValueError, "integer 0 or 1"):
            audit_manifest(meta, json.dumps(parsed).encode(), enforce_snapshot=False)

    def test_rejects_unseen_class_in_train(self):
        meta, annotations = fixtures()
        meta = meta.replace(b"val,goose honking,open,v3", b"train,goose honking,open,v3")
        with self.assertRaisesRegex(ValueError, "open-vocabulary classes must not occur"):
            audit_manifest(meta, annotations, enforce_snapshot=False)

    def test_rejects_inconsistent_class_visibility(self):
        meta, annotations = fixtures()
        meta = meta.replace(b"test,goose honking,open,v4", b"test,goose honking,close,v4")
        with self.assertRaisesRegex(ValueError, "inconsistently marked close/open"):
            audit_manifest(meta, annotations, enforce_snapshot=False)

    def test_fails_on_pinned_sha_mismatch_by_default(self):
        meta, annotations = fixtures()
        with self.assertRaisesRegex(ValueError, "metadata Git blob SHA does not match"):
            audit_manifest(meta, annotations)

    def test_cli_emits_json_report_for_unpinned_test_fixture(self):
        meta, annotations = fixtures()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "meta.csv").write_bytes(meta)
            (root / "annotations.json").write_bytes(annotations)
            report = root / "report.json"
            run = subprocess.run([
                sys.executable,
                str(Path(__file__).with_name("audit_ovavel_manifest.py")),
                "--metadata", str(root / "meta.csv"),
                "--annotations", str(root / "annotations.json"),
                "--allow-unpinned-snapshot", "--out", str(report),
            ], capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, 0, run.stderr)
            result = json.loads(report.read_text())
            self.assertEqual(result["dataset_id"], "OV-AVEBench")


if __name__ == "__main__":
    unittest.main()
