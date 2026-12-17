from __future__ import annotations
import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"tools"))
from pdom_trace_adapter_v0_1 import AdapterError, normalize_trace_bytes
from pdom_receipt_audit_v0_1 import audit_bundle
from pdom_build_interop_demo_bundle_v0_1 import build_interop_fixture

DATA=ROOT/"docs"/"research"/"pdom"/"interop"


def load_case(which):
    profile=(DATA/"profiles"/f"synthetic_{which}_v0_1.json").read_bytes()
    trace=(DATA/"traces"/f"synthetic_{which}_telemetry.json").read_bytes()
    return normalize_trace_bytes(trace,profile),profile,trace


class PdomTraceInteropTests(unittest.TestCase):
    def test_synthetic_a_and_b_normalize(self):
        self.assertEqual(load_case("a")[0]["claim_ceiling"],"telemetry_normalization_only_not_dose_or_qualification")
        self.assertEqual(load_case("b")[0]["claim_ceiling"],"telemetry_normalization_only_not_dose_or_qualification")

    def test_source_digests_bound(self):
        receipt,profile,trace=load_case("a")
        self.assertEqual(receipt["source_native_trace_sha256"],hashlib.sha256(trace).hexdigest())
        self.assertEqual(receipt["adapter_profile_sha256"],hashlib.sha256(profile).hexdigest())

    def test_native_controller_and_event_identity_preserved(self):
        receipt,_,_=load_case("a")
        self.assertEqual(receipt["source_event_id"],"SYNTHETIC-A-EVENT-0001")
        self.assertEqual(receipt["source_identity"]["head_id"]["value"],"SYNTHETIC-HEAD-A-R3")
        self.assertTrue(receipt["source_identity"]["recipe_digest"]["value"].startswith("sha256:"))

    def test_native_vendor_extensions_not_silently_dropped(self):
        receipt,_,_=load_case("a")
        self.assertIn("vendor_extension.opaque_token",receipt["unmapped_native_leaf_paths"])

    def test_measured_and_commanded_values_remain_distinct(self):
        for which in ("a","b"):
            receipt,_,_=load_case(which)
            commanded=[r for r in receipt["normalized_readings"] if r["reading_kind"]=="commanded"]
            self.assertEqual(len(commanded),1)
            self.assertFalse(commanded[0]["is_measurement"])
            self.assertTrue(all(r["is_measurement"] for r in receipt["normalized_readings"] if r["reading_kind"]=="measured"))

    def test_different_power_measurands_not_collapsed(self):
        a=next(x for x in load_case("a")[0]["normalized_readings"] if x["reading_kind"]=="measured")
        b=next(x for x in load_case("b")[0]["normalized_readings"] if x["reading_kind"]=="measured")
        self.assertNotEqual(a["quantity_id"],b["quantity_id"])

    def test_unit_conversion_arithmetic_is_explicit(self):
        a=load_case("a")[0]
        power=next(x for x in a["normalized_readings"] if x["quantity_id"]=="electrical.dc_bus_input_power")
        flow=next(x for x in a["normalized_readings"] if x["native_unit"]=="mL/min")
        self.assertEqual(power["converted_value"],450.0)
        self.assertEqual(flow["converted_value"],2.5)
        self.assertEqual(flow["volume_basis"]["basis"],"actual_at_meter")

    def test_uncertainty_missing_is_null_not_zero(self):
        trace={"timestamp":"2026-12-17T00:00:00Z","event_id":"e1","controller":"c1","v":3.0}
        profile={"profile_id":"x","profile_version":"1","source_id":"s","source_schema_version":"1",
          "source_trace_ref":"trace.json","adapter_version":"test","timestamp_path":"timestamp","event_id_path":"event_id",
          "identity_paths":{"controller":"controller"},"clock_sync":{"receipt_ref":"clock","utc_minus_source_clock_seconds":0,"offset_uncertainty_seconds":0},
          "mappings":[{"native_path":"v","quantity_id":"test.value","reading_kind":"measured","native_unit":"u","canonical_unit":"u","multiplier":1,"offset":0,"conversion_ref":"identity"}]}
        out=normalize_trace_bytes(json.dumps(trace).encode(),json.dumps(profile).encode())["normalized_readings"][0]
        self.assertIsNone(out["canonical_uncertainty"])
        self.assertEqual(out["uncertainty_status"],"not_reported")

    def test_clock_correction_and_uncertainty_are_explicit(self):
        receipt=load_case("a")[0]
        self.assertEqual(receipt["corrected_timestamp_utc"],"2026-12-17T09:00:00.125000Z")
        self.assertEqual(receipt["clock_offset_uncertainty_seconds"],0.005)

    def test_timezone_naive_fails_closed(self):
        profile=json.loads((DATA/"profiles"/"synthetic_a_v0_1.json").read_text())
        trace=json.loads((DATA/"traces"/"synthetic_a_telemetry.json").read_text())
        trace["event"]["timestamp"]="2026-12-17T09:00:00"
        with self.assertRaisesRegex(AdapterError,"timestamp_timezone_required"):
            normalize_trace_bytes(json.dumps(trace).encode(),json.dumps(profile).encode())

    def test_duplicate_native_path_fails_closed(self):
        profile=json.loads((DATA/"profiles"/"synthetic_a_v0_1.json").read_text())
        profile["mappings"].append(copy.deepcopy(profile["mappings"][0]))
        with self.assertRaisesRegex(AdapterError,"mapping_native_path_duplicated"):
            normalize_trace_bytes((DATA/"traces"/"synthetic_a_telemetry.json").read_bytes(),json.dumps(profile).encode())

    def test_flow_without_basis_fails_closed(self):
        profile=json.loads((DATA/"profiles"/"synthetic_a_v0_1.json").read_text())
        profile["mappings"][1]["volume_basis"]={"basis":"unknown"}
        with self.assertRaisesRegex(AdapterError,"volumetric_flow_basis_required"):
            normalize_trace_bytes((DATA/"traces"/"synthetic_a_telemetry.json").read_bytes(),json.dumps(profile).encode())

    def test_unhashable_flow_basis_fails_closed(self):
        profile=json.loads((DATA/"profiles"/"synthetic_a_v0_1.json").read_text())
        profile["mappings"][1]["volume_basis"]={"basis":["actual_at_meter"]}
        with self.assertRaisesRegex(AdapterError,"volumetric_flow_basis_required"):
            normalize_trace_bytes((DATA/"traces"/"synthetic_a_telemetry.json").read_bytes(),json.dumps(profile).encode())

    def test_conversion_declaration_is_not_claimed_verified(self):
        self.assertEqual(load_case("b")[0]["conversion_validation_status"],"declared_mapping_not_independently_verified")

    def test_integrated_bundle_has_17_verified_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle=Path(tmp)/"bundle"
            index_path=build_interop_fixture(bundle)
            result=audit_bundle(index_path,bundle)
            self.assertEqual(result["disposition"],"PASS_BUNDLE_INTEGRITY_NOT_QUALIFIED")
            self.assertEqual(result["files_verified"],17)

    def test_source_trace_tamper_blocks_integrated_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle=Path(tmp)/"bundle"
            index_path=build_interop_fixture(bundle,build_fixture)
            index=json.loads(index_path.read_text())
            artifact=next(x for x in index["artifacts"] if x["artifact_id"]=="source-trace-a")
            source=bundle/artifact["path"]
            source.write_text(source.read_text()+"tamper")
            self.assertEqual(audit_bundle(index_path,bundle)["disposition"],"BLOCKED")

    def test_receipt_claim_ceiling_promotion_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle=Path(tmp)/"bundle"
            index_path=build_interop_fixture(bundle,build_fixture)
            index=json.loads(index_path.read_text())
            artifact=next(x for x in index["artifacts"] if x["artifact_id"]=="normalized-receipt-a")
            path=bundle/artifact["path"]
            receipt=json.loads(path.read_text())
            receipt["claim_ceiling"]="dose_qualified"
            path.write_text(json.dumps(receipt))
            artifact["sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
            index_path.write_text(json.dumps(index))
            self.assertEqual(audit_bundle(index_path,bundle)["disposition"],"REJECTED")


if __name__=="__main__":
    unittest.main()
