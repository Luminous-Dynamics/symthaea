#!/usr/bin/env python3
"""Build a synthetic 17-artifact bundle using explicit event-quality profiles."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
SOURCE_ROOT = ROOT if (ROOT / "profiles").is_dir() else (ROOT.parent / "docs" / "research" / "pdom" / "interop")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "tools"))
from pdom_build_interop_demo_bundle_v0_1 import _add_artifact
from pdom_build_demo_bundle_v0_1 import build_fixture as build_base_fixture
from pdom_trace_adapter_v0_2 import normalize_trace_bytes


def build_interop_fixture(bundle: Path) -> Path:
    bundle.mkdir(parents=True, exist_ok=True)
    index_path = build_base_fixture(bundle)
    index = json.loads(index_path.read_text(encoding="utf-8"))
    for sub in ("traces", "profiles", "receipts"):
        (bundle / "interop_v0_2" / sub).mkdir(parents=True, exist_ok=True)
    for suffix in ("a", "b"):
        trace_name = f"synthetic_{suffix}_telemetry.json"
        profile_name = f"synthetic_{suffix}_v0_2.json"
        trace_rel = f"interop_v0_2/traces/{trace_name}"
        profile_rel = f"interop_v0_2/profiles/{profile_name}"
        receipt_rel = f"interop_v0_2/receipts/synthetic_{suffix}_normalized.json"
        trace_bytes = (SOURCE_ROOT / "traces" / trace_name).read_bytes()
        profile_document = json.loads((SOURCE_ROOT / "profiles" / profile_name).read_text(encoding="utf-8"))
        profile_document["source_trace_ref"] = trace_rel
        profile_bytes = (json.dumps(profile_document, indent=2) + "\n").encode("utf-8")
        (bundle / trace_rel).write_bytes(trace_bytes)
        (bundle / profile_rel).write_bytes(profile_bytes)
        receipt = normalize_trace_bytes(trace_bytes, profile_bytes)
        (bundle / receipt_rel).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        trace_id, profile_id, receipt_id = f"source-trace-v02-{suffix}", f"adapter-profile-v02-{suffix}", f"normalized-receipt-v02-{suffix}"
        _add_artifact(index, bundle, trace_id, "process_trace", trace_rel)
        _add_artifact(index, bundle, profile_id, "adapter_profile", profile_rel)
        _add_artifact(index, bundle, receipt_id, "normalized_trace_receipt", receipt_rel, [trace_id, profile_id])
    index["required_artifact_ids"] = sorted(set(index["required_artifact_ids"]))
    index["required_roles"] = sorted(set(index["required_roles"]))
    index_path.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return index_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    print(build_interop_fixture(args.output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
