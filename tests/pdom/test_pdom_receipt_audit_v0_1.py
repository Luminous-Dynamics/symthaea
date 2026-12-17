from __future__ import annotations

import copy
import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from pdom_receipt_audit_v0_1 import audit_bundle


def build_fixture(bundle: Path) -> Path:
    """Build a synthetic evidence bundle for deterministic contract tests."""
    art = bundle / "artifacts"
    art.mkdir(parents=True, exist_ok=True)
    payloads = {
        "passport.json": '{"passport_id":"SYNTHETIC-PASS-001"}\n',
        "study-record.json": '{"study_id":"SYNTHETIC-STUDY-001"}\n',
        "protocol.md": "# Synthetic protocol\n",
        "calibration.json": '{"certificate":"SYNTHETIC-CAL-001"}\n',
        "method.md": "# Synthetic method\n",
        "raw.csv": "specimen_id,lap_shear_strength_MPa\nSYNTHETIC-1,1.0\n",
        "analysis.py": "# Synthetic analysis reference only\n",
        "result.json": '{"result":"synthetic only"}\n',
        "safety.md": "Synthetic risk review placeholder.\n",
        "byproducts.md": "Synthetic byproduct inventory placeholder.\n",
        "waste.md": "Synthetic waste route placeholder.\n",
    }
    for name, content in payloads.items():
        (art / name).write_text(content, encoding="utf-8")

    specs = [
        ("passport", "process_passport", "passport.json", []),
        ("study", "study_record", "study-record.json", ["passport", "protocol"]),
        ("protocol", "preregistration", "protocol.md", []),
        ("cal", "calibration", "calibration.json", []),
        ("method", "method", "method.md", []),
        ("raw", "raw_data", "raw.csv", ["passport", "cal", "method"]),
        ("analysis", "analysis", "analysis.py", ["raw"]),
        ("result", "result", "result.json", ["analysis"]),
        ("safety", "safety_review", "safety.md", ["passport"]),
        ("byproducts", "byproduct_report", "byproducts.md", ["passport"]),
        ("waste", "waste_route", "waste.md", ["passport"]),
    ]
    artifacts = []
    for aid, role, filename, parents in specs:
        file_path = art / filename
        entry = {
            "artifact_id": aid,
            "path": f"artifacts/{filename}",
            "sha256": hashlib.sha256(file_path.read_bytes()).hexdigest(),
            "media_type": "text/plain",
            "role": role,
            "created_at": "2026-12-01T00:00:00Z",
            "parent_artifact_ids": parents,
        }
        if aid == "cal":
            entry["calibration"] = {
                "instrument_id": "synthetic-tensile-01",
                "measurands": ["lap_shear_strength"],
                "valid_from": "2026-10-01T00:00:00Z",
                "valid_until": "2027-01-01T00:00:00Z",
            }
        if aid == "method":
            entry["method_scope"] = {
                "application_domain": "surface_engineering",
                "endpoint_id": "aged_lap_shear",
                "method_revision": "synthetic-r1",
            }
        if aid == "raw":
            entry["measurement"] = {
                "instrument_id": "synthetic-tensile-01",
                "measurand": "lap_shear_strength",
                "measured_at": "2026-11-15T12:00:00Z",
                "calibration_artifact_id": "cal",
                "method_artifact_id": "method",
                "application_domain": "surface_engineering",
                "endpoint_id": "aged_lap_shear",
            }
        artifacts.append(entry)

    index = {
        "bundle_id": "SYNTHETIC-PDOM-BUNDLE-001",
        "schema_version": "0.1",
        "claim_ceiling": "structural_only",
        "required_artifact_ids": ["passport", "study", "protocol", "cal", "method", "raw", "analysis", "result", "safety", "byproducts", "waste"],
        "required_roles": ["process_passport", "study_record", "preregistration", "calibration", "method", "raw_data", "analysis", "result", "safety_review", "byproduct_report", "waste_route"],
        "artifacts": artifacts,
    }
    bundle.mkdir(parents=True, exist_ok=True)
    index_path = bundle / "index.json"
    index_path.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return index_path


class ReceiptAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "bundle"
        self.index_path = build_fixture(self.root)
        self.index = json.loads(self.index_path.read_text(encoding="utf-8"))

    def tearDown(self):
        self.temp.cleanup()

    def write_index(self):
        self.index_path.write_text(json.dumps(self.index, indent=2), encoding="utf-8")

    def run_audit(self):
        self.write_index()
        return audit_bundle(self.index_path, self.root)

    def artifact(self, artifact_id):
        return next(x for x in self.index["artifacts"] if x["artifact_id"] == artifact_id)

    def test_valid_bundle_is_integrity_pass_not_qualification(self):
        result = self.run_audit()
        self.assertEqual(result["disposition"], "PASS_BUNDLE_INTEGRITY_NOT_QUALIFIED")
        self.assertEqual(result["files_verified"], 11)

    def test_tampered_raw_file_blocks(self):
        path = self.root / self.artifact("raw")["path"]
        path.write_text(path.read_text() + "tampered\n", encoding="utf-8")
        result = self.run_audit()
        self.assertEqual(result["disposition"], "BLOCKED")
        self.assertIn("artifact_digest_mismatch:raw", result["reasons"])

    def test_missing_required_file_blocks(self):
        (self.root / self.artifact("result")["path"]).unlink()
        result = self.run_audit()
        self.assertEqual(result["disposition"], "BLOCKED")
        self.assertIn("artifact_file_missing:result", result["reasons"])

    def test_path_traversal_is_rejected(self):
        self.artifact("raw")["path"] = "../outside.csv"
        result = self.run_audit()
        self.assertEqual(result["disposition"], "REJECTED")
        self.assertIn("artifact_path_unsafe:raw", result["reasons"])

    def test_absolute_path_is_rejected(self):
        self.artifact("raw")["path"] = "/etc/passwd"
        result = self.run_audit()
        self.assertEqual(result["disposition"], "REJECTED")

    def test_symlink_is_rejected(self):
        original = self.root / self.artifact("raw")["path"]
        original.unlink()
        target = self.root / "artifacts" / "link.csv"
        target.symlink_to(self.root / "artifacts" / "study-record.json")
        self.artifact("raw")["path"] = "artifacts/link.csv"
        result = self.run_audit()
        self.assertEqual(result["disposition"], "REJECTED")
        self.assertIn("artifact_path_symlink_forbidden:raw", result["reasons"])

    def test_duplicate_artifact_id_rejected(self):
        self.index["artifacts"].append(copy.deepcopy(self.artifact("raw")))
        result = self.run_audit()
        self.assertEqual(result["disposition"], "REJECTED")
        self.assertIn("duplicate_artifact_id:raw", result["reasons"])

    def test_duplicate_artifact_path_rejected(self):
        self.artifact("analysis")["path"] = self.artifact("raw")["path"]
        result = self.run_audit()
        self.assertEqual(result["disposition"], "REJECTED")
        self.assertIn("duplicate_artifact_path:artifacts/raw.csv", result["reasons"])

    def test_missing_parent_reference_blocks(self):
        self.artifact("analysis")["parent_artifact_ids"] = ["ghost"]
        result = self.run_audit()
        self.assertEqual(result["disposition"], "BLOCKED")
        self.assertIn("artifact_parent_reference_missing:analysis:ghost", result["reasons"])

    def test_parent_cycle_rejected(self):
        self.artifact("passport")["parent_artifact_ids"] = ["result"]
        result = self.run_audit()
        self.assertEqual(result["disposition"], "REJECTED")
        self.assertIn("artifact_provenance_cycle", result["reasons"])

    def test_expired_calibration_blocks(self):
        self.artifact("cal")["calibration"]["valid_until"] = "2026-11-01T00:00:00Z"
        result = self.run_audit()
        self.assertEqual(result["disposition"], "BLOCKED")
        self.assertIn("calibration_not_valid_at_measurement:raw", result["reasons"])

    def test_wrong_calibration_instrument_blocks(self):
        self.artifact("cal")["calibration"]["instrument_id"] = "other-instrument"
        result = self.run_audit()
        self.assertEqual(result["disposition"], "BLOCKED")
        self.assertIn("calibration_instrument_mismatch:raw", result["reasons"])

    def test_wrong_calibration_measurand_blocks(self):
        self.artifact("cal")["calibration"]["measurands"] = ["temperature"]
        result = self.run_audit()
        self.assertEqual(result["disposition"], "BLOCKED")
        self.assertIn("calibration_measurand_mismatch:raw", result["reasons"])

    def test_wrong_method_domain_blocks(self):
        self.artifact("method")["method_scope"]["application_domain"] = "agriculture"
        result = self.run_audit()
        self.assertEqual(result["disposition"], "BLOCKED")
        self.assertIn("method_domain_scope_mismatch:raw", result["reasons"])

    def test_wrong_method_endpoint_blocks(self):
        self.artifact("method")["method_scope"]["endpoint_id"] = "contact_angle"
        result = self.run_audit()
        self.assertEqual(result["disposition"], "BLOCKED")
        self.assertIn("method_endpoint_scope_mismatch:raw", result["reasons"])

    def test_calibration_without_lineage_blocks(self):
        self.artifact("raw")["parent_artifact_ids"] = ["passport", "method"]
        result = self.run_audit()
        self.assertEqual(result["disposition"], "BLOCKED")
        self.assertIn("measurement_calibration_not_in_lineage:raw", result["reasons"])

    def test_method_without_lineage_blocks(self):
        self.artifact("raw")["parent_artifact_ids"] = ["passport", "cal"]
        result = self.run_audit()
        self.assertEqual(result["disposition"], "BLOCKED")
        self.assertIn("measurement_method_not_in_lineage:raw", result["reasons"])

    def test_missing_required_role_blocks(self):
        self.index["required_roles"].append("other")
        result = self.run_audit()
        self.assertEqual(result["disposition"], "BLOCKED")
        self.assertIn("required_role_missing:other", result["reasons"])

    def test_naive_measurement_timestamp_blocks(self):
        self.artifact("raw")["measurement"]["measured_at"] = "2026-11-15T12:00:00"
        result = self.run_audit()
        self.assertEqual(result["disposition"], "BLOCKED")
        self.assertIn("measurement_raw_measured_at_timezone_required", result["reasons"])

    def test_reversed_calibration_interval_rejected(self):
        self.artifact("cal")["calibration"]["valid_from"] = "2027-01-01T00:00:00Z"
        self.artifact("cal")["calibration"]["valid_until"] = "2026-01-01T00:00:00Z"
        result = self.run_audit()
        self.assertEqual(result["disposition"], "REJECTED")
        self.assertIn("calibration_validity_interval_reversed:cal", result["reasons"])

    def test_unsupported_claim_ceiling_rejected(self):
        self.index["claim_ceiling"] = "guaranteed"
        result = self.run_audit()
        self.assertEqual(result["disposition"], "REJECTED")

    def test_external_index_digest_pin_accepts_exact_manifest(self):
        self.write_index()
        digest = hashlib.sha256(self.index_path.read_bytes()).hexdigest()
        result = audit_bundle(self.index_path, self.root, digest)
        self.assertEqual(result["disposition"], "PASS_BUNDLE_INTEGRITY_NOT_QUALIFIED")
        self.assertTrue(result["index_digest_pinned"])

    def test_external_index_digest_pin_rejects_modified_manifest(self):
        self.write_index()
        digest = hashlib.sha256(self.index_path.read_bytes()).hexdigest()
        self.index["claim_ceiling"] = "descriptive"
        self.write_index()
        result = audit_bundle(self.index_path, self.root, digest)
        self.assertEqual(result["disposition"], "REJECTED")
        self.assertIn("index_digest_pin_mismatch", result["reasons"])

    def test_measurement_context_requires_raw_data_role(self):
        self.artifact("analysis")["measurement"] = copy.deepcopy(self.artifact("raw")["measurement"])
        self.artifact("analysis")["parent_artifact_ids"] = ["cal", "method"]
        result = self.run_audit()
        self.assertEqual(result["disposition"], "REJECTED")
        self.assertIn("measurement_context_requires_raw_data_role:analysis", result["reasons"])


    def test_unhashable_role_rejected_without_crash(self):
        self.artifact("raw")["role"] = ["raw_data"]
        self.assertEqual(self.run_audit()["disposition"], "REJECTED")

    def test_unhashable_claim_ceiling_rejected_without_crash(self):
        self.index["claim_ceiling"] = {"claim": "guaranteed"}
        self.assertEqual(self.run_audit()["disposition"], "REJECTED")

    def test_unhashable_sha256_rejected_without_crash(self):
        self.artifact("raw")["sha256"] = ["a" * 64]
        self.assertEqual(self.run_audit()["disposition"], "REJECTED")

    def test_long_provenance_chain_does_not_recurse(self):
        bundle = Path(self.temp.name) / "long-chain"
        artifacts = []
        count = 1200
        payload = b"x"
        digest = hashlib.sha256(payload).hexdigest()
        artifacts_dir = bundle / "artifacts"
        artifacts_dir.mkdir(parents=True)
        for i in range(count):
            filename = f"node-{i:04d}.bin"
            (artifacts_dir / filename).write_bytes(payload)
            artifacts.append({
                "artifact_id": f"node-{i}",
                "path": f"artifacts/{filename}",
                "sha256": digest,
                "media_type": "application/octet-stream",
                "role": "other",
                "created_at": "2026-12-01T00:00:00Z",
                "parent_artifact_ids": [f"node-{i+1}"] if i < count - 1 else [],
            })
        index = {
            "bundle_id": "SYNTHETIC-LONG-CHAIN",
            "schema_version": "0.1",
            "claim_ceiling": "structural_only",
            "required_artifact_ids": [],
            "required_roles": ["other"],
            "artifacts": artifacts,
        }
        index_path = bundle / "index.json"
        index_path.write_text(json.dumps(index), encoding="utf-8")
        result = audit_bundle(index_path, bundle)
        self.assertEqual(result["disposition"], "PASS_BUNDLE_INTEGRITY_NOT_QUALIFIED")
        self.assertEqual(result["files_verified"], count)

    def test_duplicate_parent_reference_rejected(self):
        self.artifact("analysis")["parent_artifact_ids"] = ["raw", "raw"]
        result = self.run_audit()
        self.assertEqual(result["disposition"], "REJECTED")
        self.assertIn("artifact_analysis_parents_duplicated", result["reasons"])


if __name__ == "__main__":
    unittest.main()
