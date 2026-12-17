from __future__ import annotations
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
PROJECT=ROOT/"docs"/"research"/"pdom"/"interop"
sys.path.insert(0,str(ROOT/"tools"))
sys.path.insert(0,str(ROOT/"interop"))
from pdom_trace_adapter_v0_2 import AdapterError, normalize_trace_bytes
from pdom_build_interop_demo_bundle_v0_2 import build_interop_fixture
from pdom_receipt_audit_v0_1 import audit_bundle


def load_case(which):
    trace=(PROJECT/"traces"/f"synthetic_{which}_telemetry.json").read_bytes()
    profile=json.loads((PROJECT/"profiles"/f"synthetic_{which}_v0_2.json").read_text())
    profile["source_trace_ref"]=f"interop_v0_2/traces/synthetic_{which}_telemetry.json"
    profile_bytes=(json.dumps(profile,indent=2)+"\n").encode()
    return normalize_trace_bytes(trace,profile_bytes),trace,profile_bytes


class TraceQualityV02Tests(unittest.TestCase):
    def test_source_quality_good_is_explicit_for_a_and_b(self):
        for which in ("a","b"):
            receipt,_,_=load_case(which)
            self.assertEqual(receipt["receipt_version"],"0.2")
            self.assertEqual(receipt["source_quality"]["mapped_state"],"good")
            self.assertEqual(receipt["source_quality"]["mapping_status"],"declared_exact_code_mapping_not_independently_verified")
            self.assertTrue(all(x["event_quality_state"]=="good" for x in receipt["normalized_readings"]))

    def test_unknown_quality_code_maps_to_unknown_not_good(self):
        profile=json.loads((PROJECT/"profiles/synthetic_a_v0_2.json").read_text())
        trace=json.loads((PROJECT/"traces/synthetic_a_telemetry.json").read_text())
        trace["telemetry"]["status_code"]="UNREGISTERED-STATUS"
        receipt=normalize_trace_bytes(json.dumps(trace).encode(),json.dumps(profile).encode())
        self.assertEqual(receipt["source_quality"]["mapped_state"],"unknown")
        self.assertFalse(any(x["event_quality_state"]=="good" for x in receipt["normalized_readings"]))

    def test_bad_source_quality_is_preserved_as_invalid(self):
        profile=json.loads((PROJECT/"profiles/synthetic_a_v0_2.json").read_text())
        trace=json.loads((PROJECT/"traces/synthetic_a_telemetry.json").read_text())
        trace["telemetry"]["status_code"]="SYNTHETIC-INVALID"
        receipt=normalize_trace_bytes(json.dumps(trace).encode(),json.dumps(profile).encode())
        self.assertEqual(receipt["source_quality"]["mapped_state"],"invalid")
        self.assertTrue(all(x["event_quality_state"]=="invalid" for x in receipt["normalized_readings"]))

    def test_quality_context_is_required(self):
        profile=json.loads((PROJECT/"profiles/synthetic_a_v0_2.json").read_text())
        del profile["quality_context"]
        trace=(PROJECT/"traces/synthetic_a_telemetry.json").read_bytes()
        with self.assertRaisesRegex(AdapterError,"quality_context_required"):
            normalize_trace_bytes(trace,json.dumps(profile).encode())

    def test_quality_code_map_values_are_enumerated(self):
        profile=json.loads((PROJECT/"profiles/synthetic_a_v0_2.json").read_text())
        profile["quality_context"]["code_map"]["SYNTHETIC-OK"]="pass-all"
        trace=(PROJECT/"traces/synthetic_a_telemetry.json").read_bytes()
        with self.assertRaisesRegex(AdapterError,"quality_code_map_entry_invalid"):
            normalize_trace_bytes(trace,json.dumps(profile).encode())

    def test_source_quality_non_string_blocks(self):
        profile=json.loads((PROJECT/"profiles/synthetic_a_v0_2.json").read_text())
        trace=json.loads((PROJECT/"traces/synthetic_a_telemetry.json").read_text())
        trace["telemetry"]["status_code"]=True
        with self.assertRaisesRegex(AdapterError,"quality_native_code_invalid"):
            normalize_trace_bytes(json.dumps(trace).encode(),json.dumps(profile).encode())

    def test_v02_bundle_quality_good_passes_integrity_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle=Path(tmp)/"bundle"
            index=build_interop_fixture(bundle)
            result=audit_bundle(index,bundle)
            self.assertEqual(result["disposition"],"PASS_BUNDLE_INTEGRITY_NOT_QUALIFIED")
            self.assertEqual(result["normalized_quality_events_checked"],2)
            self.assertEqual(result["normalized_quality_events_not_assessed"],0)

    def test_v01_receipts_are_explicitly_marked_quality_not_assessed(self):
        from pdom_build_interop_demo_bundle_v0_1 import build_interop_fixture as build_v01
        with tempfile.TemporaryDirectory() as tmp:
            bundle=Path(tmp)/"bundle"
            index=build_v01(bundle)
            result=audit_bundle(index,bundle)
            self.assertEqual(result["disposition"],"PASS_BUNDLE_INTEGRITY_NOT_QUALIFIED")
            self.assertEqual(result["normalized_quality_events_checked"],0)
            self.assertEqual(result["normalized_quality_events_not_assessed"],2)

    def test_bad_quality_state_blocks_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle=Path(tmp)/"bundle"
            index_path=build_interop_fixture(bundle)
            index=json.loads(index_path.read_text())
            profile_art=next(x for x in index["artifacts"] if x["artifact_id"]=="adapter-profile-v02-a")
            profile_path=bundle/profile_art["path"]
            profile=json.loads(profile_path.read_text())
            profile["quality_context"]["code_map"]["SYNTHETIC-OK"]="invalid"
            profile_path.write_text(json.dumps(profile))
            profile_art["sha256"]=hashlib.sha256(profile_path.read_bytes()).hexdigest()
            receipt_art=next(x for x in index["artifacts"] if x["artifact_id"]=="normalized-receipt-v02-a")
            trace_art=next(x for x in index["artifacts"] if x["artifact_id"]=="source-trace-v02-a")
            receipt=normalize_trace_bytes((bundle/trace_art["path"]).read_bytes(),profile_path.read_bytes())
            receipt_path=bundle/receipt_art["path"]
            receipt_path.write_text(json.dumps(receipt))
            receipt_art["sha256"]=hashlib.sha256(receipt_path.read_bytes()).hexdigest()
            index_path.write_text(json.dumps(index))
            result=audit_bundle(index_path,bundle)
            self.assertEqual(result["disposition"],"BLOCKED")
            self.assertTrue(any("source_quality_not_good" in x for x in result["reasons"]))

    def test_receipt_quality_promotion_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle=Path(tmp)/"bundle"
            index_path=build_interop_fixture(bundle)
            index=json.loads(index_path.read_text())
            receipt_art=next(x for x in index["artifacts"] if x["artifact_id"]=="normalized-receipt-v02-a")
            receipt_path=bundle/receipt_art["path"]
            receipt=json.loads(receipt_path.read_text())
            receipt["source_quality"]["mapped_state"]="invalid"
            receipt_path.write_text(json.dumps(receipt))
            receipt_art["sha256"]=hashlib.sha256(receipt_path.read_bytes()).hexdigest()
            index_path.write_text(json.dumps(index))
            result=audit_bundle(index_path,bundle)
            self.assertEqual(result["disposition"],"REJECTED")
            self.assertIn("normalized_trace_receipt_quality_state_promotion:normalized-receipt-v02-a",result["reasons"])

    def test_per_reading_quality_promotion_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle=Path(tmp)/"bundle"
            index_path=build_interop_fixture(bundle)
            index=json.loads(index_path.read_text())
            artifact=next(x for x in index["artifacts"] if x["artifact_id"]=="normalized-receipt-v02-a")
            path=bundle/artifact["path"]
            receipt=json.loads(path.read_text())
            receipt["normalized_readings"][0]["event_quality_state"]="invalid"
            path.write_text(json.dumps(receipt))
            artifact["sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
            index_path.write_text(json.dumps(index))
            result=audit_bundle(index_path,bundle)
            self.assertEqual(result["disposition"],"REJECTED")
            self.assertIn("normalized_trace_receipt_reading_quality_state_mismatch:normalized-receipt-v02-a:0",result["reasons"])

    def test_receipt_numeric_projection_tamper_detected_after_rehash(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle=Path(tmp)/"bundle"
            index_path=build_interop_fixture(bundle)
            index=json.loads(index_path.read_text())
            artifact=next(x for x in index["artifacts"] if x["artifact_id"]=="normalized-receipt-v02-a")
            path=bundle/artifact["path"]
            receipt=json.loads(path.read_text())
            receipt["normalized_readings"][0]["converted_value"] += 123.0
            path.write_text(json.dumps(receipt))
            artifact["sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
            index_path.write_text(json.dumps(index))
            result=audit_bundle(index_path,bundle)
            self.assertEqual(result["disposition"],"BLOCKED")
            self.assertIn("normalized_trace_receipt_replay_mismatch:normalized-receipt-v02-a",result["reasons"])

    def test_receipt_source_identity_tamper_detected_after_rehash(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle=Path(tmp)/"bundle"
            index_path=build_interop_fixture(bundle)
            index=json.loads(index_path.read_text())
            artifact=next(x for x in index["artifacts"] if x["artifact_id"]=="normalized-receipt-v02-b")
            path=bundle/artifact["path"]
            receipt=json.loads(path.read_text())
            receipt["source_identity"]["controller_id"]["value"]="SYNTHETIC-FORGED-CONTROLLER"
            path.write_text(json.dumps(receipt))
            artifact["sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
            index_path.write_text(json.dumps(index))
            result=audit_bundle(index_path,bundle)
            self.assertEqual(result["disposition"],"BLOCKED")
            self.assertIn("normalized_trace_receipt_replay_mismatch:normalized-receipt-v02-b",result["reasons"])


if __name__=="__main__":
    unittest.main()
