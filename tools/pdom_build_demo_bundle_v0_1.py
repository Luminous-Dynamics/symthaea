#!/usr/bin/env python3
"""Create a synthetic PDOM evidence bundle for local conformance testing."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path


def build_fixture(bundle: Path) -> Path:
    artifacts_dir = bundle / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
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
        (artifacts_dir / name).write_text(content, encoding="utf-8")

    specifications = [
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
    records = []
    for artifact_id, role, filename, parents in specifications:
        file_path = artifacts_dir / filename
        record = {
            "artifact_id": artifact_id,
            "path": f"artifacts/{filename}",
            "sha256": hashlib.sha256(file_path.read_bytes()).hexdigest(),
            "media_type": "text/plain",
            "role": role,
            "created_at": "2026-12-01T00:00:00Z",
            "parent_artifact_ids": parents,
        }
        if artifact_id == "cal":
            record["calibration"] = {
                "instrument_id": "synthetic-tensile-01",
                "measurands": ["lap_shear_strength"],
                "valid_from": "2026-10-01T00:00:00Z",
                "valid_until": "2027-01-01T00:00:00Z",
            }
        elif artifact_id == "method":
            record["method_scope"] = {
                "application_domain": "surface_engineering",
                "endpoint_id": "aged_lap_shear",
                "method_revision": "synthetic-r1",
            }
        elif artifact_id == "raw":
            record["measurement"] = {
                "instrument_id": "synthetic-tensile-01",
                "measurand": "lap_shear_strength",
                "measured_at": "2026-11-15T12:00:00Z",
                "calibration_artifact_id": "cal",
                "method_artifact_id": "method",
                "application_domain": "surface_engineering",
                "endpoint_id": "aged_lap_shear",
            }
        records.append(record)

    index = {
        "bundle_id": "SYNTHETIC-PDOM-BUNDLE-001",
        "schema_version": "0.1",
        "claim_ceiling": "structural_only",
        "required_artifact_ids": ["passport", "study", "protocol", "cal", "method", "raw", "analysis", "result", "safety", "byproducts", "waste"],
        "required_roles": ["process_passport", "study_record", "preregistration", "calibration", "method", "raw_data", "analysis", "result", "safety_review", "byproduct_report", "waste_route"],
        "artifacts": records,
    }
    bundle.mkdir(parents=True, exist_ok=True)
    index_path = bundle / "index.json"
    index_path.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return index_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    print(build_fixture(args.output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
