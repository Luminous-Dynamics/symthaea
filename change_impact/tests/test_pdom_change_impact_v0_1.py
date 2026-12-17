from __future__ import annotations
import json
import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"change_impact"))
from pdom_change_impact_v0_1 import analyze_change_impact

FIX=ROOT/"change_impact"/"fixtures"
MODEL=(FIX/"qualification_model.synthetic.json").read_bytes()


def change(path):
    return json.dumps({"change_id":"SYNTHETIC-CHANGE","changed_paths":[path]}).encode()


def statuses(result):
    return {x["claim_id"]:x["status"] for x in result["claims"]}


class ChangeImpactTests(unittest.TestCase):
    def test_substrate_lot_invalidates_surface_not_paw(self):
        result=analyze_change_impact(MODEL,change("substrate.material_lot"))
        state=statuses(result)
        self.assertEqual(result["disposition"],"IMPACT_ANALYSIS_COMPLETE_NOT_REQUALIFIED")
        self.assertEqual(state["surface_bond_performance_within_tested_envelope"],"INVALIDATED_REQUALIFICATION_REQUIRED")
        self.assertEqual(state["paw_response_within_tested_envelope"],"UNCHANGED_BY_DECLARED_CHANGE_NOT_REQUALIFIED")
        self.assertIn("surface_material_identity",result["invalidated_evidence"])
        self.assertIn("surface_analysis",result["invalidated_evidence"])
        self.assertNotIn("paw_biological_response",result["invalidated_evidence"])

    def test_seed_lot_invalidates_paw_not_surface(self):
        state=statuses(analyze_change_impact(MODEL,change("seed.cultivar_lot")))
        self.assertEqual(state["paw_response_within_tested_envelope"],"INVALIDATED_REQUALIFICATION_REQUIRED")
        self.assertEqual(state["surface_bond_performance_within_tested_envelope"],"UNCHANGED_BY_DECLARED_CHANGE_NOT_REQUALIFIED")

    def test_surface_method_revision_invalidates_surface_only(self):
        state=statuses(analyze_change_impact(MODEL,change("method.surface_endpoint_revision")))
        self.assertEqual(state["surface_bond_performance_within_tested_envelope"],"INVALIDATED_REQUALIFICATION_REQUIRED")
        self.assertEqual(state["paw_response_within_tested_envelope"],"UNCHANGED_BY_DECLARED_CHANGE_NOT_REQUALIFIED")

    def test_paw_assay_revision_invalidates_paw_only(self):
        state=statuses(analyze_change_impact(MODEL,change("method.paw_assay_revision")))
        self.assertEqual(state["paw_response_within_tested_envelope"],"INVALIDATED_REQUALIFICATION_REQUIRED")
        self.assertEqual(state["surface_bond_performance_within_tested_envelope"],"UNCHANGED_BY_DECLARED_CHANGE_NOT_REQUALIFIED")

    def test_firmware_change_invalidates_both_claims(self):
        state=statuses(analyze_change_impact(MODEL,change("equipment.firmware")))
        self.assertTrue(all(x=="INVALIDATED_REQUALIFICATION_REQUIRED" for x in state.values()))

    def test_adapter_profile_change_invalidates_trace_dependents(self):
        result=analyze_change_impact(MODEL,change("adapter.profile_sha256"))
        self.assertIn("native_process_trace",result["invalidated_evidence"])
        self.assertIn("surface_analysis",result["invalidated_evidence"])
        self.assertIn("paw_biological_response",result["invalidated_evidence"])

    def test_paw_storage_protocol_invalidates_paw_not_surface(self):
        state=statuses(analyze_change_impact(MODEL,change("paw.storage_protocol")))
        self.assertEqual(state["paw_response_within_tested_envelope"],"INVALIDATED_REQUALIFICATION_REQUIRED")
        self.assertEqual(state["surface_bond_performance_within_tested_envelope"],"UNCHANGED_BY_DECLARED_CHANGE_NOT_REQUALIFIED")

    def test_unregistered_change_path_blocks_all_claims(self):
        result=analyze_change_impact(MODEL,change("equipment.private_extension_field"))
        self.assertEqual(result["disposition"],"BLOCKED")
        self.assertTrue(all(x["status"]=="BLOCKED_UNCLASSIFIED_CHANGE" for x in result["claims"]))

    def test_registered_but_unreferenced_domain_blocks(self):
        model=json.loads(MODEL)
        model["scope_registry"]["unused.path"]=["unreferenced_domain"]
        result=analyze_change_impact(json.dumps(model).encode(),change("unused.path"))
        self.assertEqual(result["disposition"],"BLOCKED")
        self.assertIn("change_domain_has_no_declared_dependency:unreferenced_domain",result["reasons"])

    def test_evidence_cycle_rejected(self):
        model=json.loads(MODEL)
        model["evidence"][0]["depends_on"]=["surface_analysis"]
        result=analyze_change_impact(json.dumps(model).encode(),change("substrate.material_lot"))
        self.assertEqual(result["disposition"],"REJECTED")
        self.assertIn("evidence_dependency_cycle",result["reasons"])

    def test_missing_evidence_parent_rejected(self):
        model=json.loads(MODEL)
        model["evidence"][0]["depends_on"]=["ghost"]
        result=analyze_change_impact(json.dumps(model).encode(),change("substrate.material_lot"))
        self.assertEqual(result["disposition"],"REJECTED")
        self.assertIn("evidence_parent_missing:process_passport:ghost",result["reasons"])

    def test_claim_missing_evidence_rejected(self):
        model=json.loads(MODEL)
        model["claims"][0]["requires_evidence"].append("nonexistent")
        result=analyze_change_impact(json.dumps(model).encode(),change("substrate.material_lot"))
        self.assertEqual(result["disposition"],"REJECTED")
        self.assertIn("claim_evidence_missing:surface_bond_performance_within_tested_envelope:nonexistent",result["reasons"])

    def test_empty_changed_paths_blocks(self):
        result=analyze_change_impact(MODEL,json.dumps({"change_id":"empty","changed_paths":[]}).encode())
        self.assertEqual(result["disposition"],"BLOCKED")

    def test_duplicate_changed_paths_rejected(self):
        result=analyze_change_impact(MODEL,json.dumps({"change_id":"dup","changed_paths":["substrate.material_lot","substrate.material_lot"]}).encode())
        self.assertEqual(result["disposition"],"REJECTED")

    def test_duplicate_json_keys_rejected(self):
        result=analyze_change_impact(MODEL,b'{"change_id":"a","change_id":"b","changed_paths":["substrate.material_lot"]}')
        self.assertEqual(result["disposition"],"REJECTED")
        self.assertIn("duplicate_json_key:change_id",result["reasons"])

    def test_deterministic_scope_output_under_key_order_permutation(self):
        change_doc={"change_id":"lot","changed_paths":["substrate.material_lot","method.surface_endpoint_revision"]}
        result_a=analyze_change_impact(MODEL,json.dumps(change_doc).encode())
        reversed_doc={"changed_paths":change_doc["changed_paths"],"change_id":"lot"}
        result_b=analyze_change_impact(MODEL,json.dumps(reversed_doc).encode())
        self.assertEqual(result_a["changed_domains"],result_b["changed_domains"])
        self.assertEqual(result_a["invalidated_evidence"],result_b["invalidated_evidence"])
        self.assertEqual(statuses(result_a),statuses(result_b))

    def test_combined_surface_and_paw_changes_invalidate_both(self):
        doc={"change_id":"combined","changed_paths":["substrate.material_lot","seed.cultivar_lot"]}
        state=statuses(analyze_change_impact(MODEL,json.dumps(doc).encode()))
        self.assertTrue(all(x=="INVALIDATED_REQUALIFICATION_REQUIRED" for x in state.values()))

    def test_calibration_change_invalidates_measurement_dependents(self):
        result=analyze_change_impact(MODEL,change("measurement.calibration_ref"))
        self.assertIn("surface_endpoint",result["invalidated_evidence"])
        self.assertIn("paw_biological_response",result["invalidated_evidence"])

    def test_unaffected_never_claimed_requalified(self):
        result=analyze_change_impact(MODEL,change("substrate.material_lot"))
        untouched=[x for x in result["claims"] if x["status"].startswith("UNCHANGED")]
        self.assertTrue(untouched)
        self.assertTrue(all("NOT_REQUALIFIED" in x["status"] for x in untouched))
        self.assertEqual(result["disposition"],"IMPACT_ANALYSIS_COMPLETE_NOT_REQUALIFIED")

    def test_unregistered_declared_scope_rejected(self):
        model=json.loads(MODEL)
        model["claims"][0]["sensitive_domains"].append("undeclared_domain")
        result=analyze_change_impact(json.dumps(model).encode(),change("substrate.material_lot"))
        self.assertEqual(result["disposition"],"REJECTED")
        self.assertTrue(any("domain_not_registered" in r for r in result["reasons"]))

    def test_unknown_model_field_rejected(self):
        model=json.loads(MODEL); model["unchecked_extension"]={"surprise":True}
        result=analyze_change_impact(json.dumps(model).encode(),change("substrate.material_lot"))
        self.assertEqual(result["disposition"],"REJECTED")
        self.assertIn("model_unexpected_fields:unchecked_extension",result["reasons"])

    def test_unknown_change_field_rejected(self):
        payload={"change_id":"x","changed_paths":["substrate.material_lot"],"impact":"all"}
        result=analyze_change_impact(MODEL,json.dumps(payload).encode())
        self.assertEqual(result["disposition"],"REJECTED")
        self.assertIn("change_fields_missing_or_unexpected",result["reasons"])

    def test_unhashable_domain_member_rejected_without_crash(self):
        model=json.loads(MODEL)
        model["scope_registry"]["bad.path"]=[["nested"]]
        result=analyze_change_impact(json.dumps(model).encode(),change("substrate.material_lot"))
        self.assertEqual(result["disposition"],"REJECTED")
        self.assertTrue(any("must_be_nonempty_string_array" in r for r in result["reasons"]))

    def test_unhashable_changed_path_rejected_without_crash(self):
        payload={"change_id":"x","changed_paths":[["nested"]]}
        result=analyze_change_impact(MODEL,json.dumps(payload).encode())
        self.assertEqual(result["disposition"],"BLOCKED")

    def test_change_id_and_model_id_echoed(self):
        result=analyze_change_impact(MODEL,change("substrate.material_lot"))
        self.assertEqual(result["change_id"],"SYNTHETIC-CHANGE")
        self.assertEqual(result["model_id"],"SYNTHETIC-PDOM-QUALIFICATION-MODEL-001")


if __name__=="__main__":
    unittest.main()
