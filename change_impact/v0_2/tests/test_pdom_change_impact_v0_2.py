from __future__ import annotations
import copy
import hashlib
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "change_impact"))
sys.path.insert(0, str(ROOT / "change_impact" / "v0_2"))
from pdom_change_impact_v0_2 import evaluate_governed_change

FIX = Path(__file__).parent.parent / "fixtures"
MODEL_BYTES = (FIX / "governed_model.synthetic.json").read_bytes()
APPROVAL_BYTES = (FIX / "approval_record.synthetic.json").read_bytes()
CHANGE_BYTES = (FIX / "change_event.synthetic.json").read_bytes()
MODEL_PIN = hashlib.sha256(MODEL_BYTES).hexdigest()
APPROVAL_PIN = hashlib.sha256(APPROVAL_BYTES).hexdigest()
EVALUATION_TIME = "2026-12-17T12:00:00Z"


def call(model=None, approval=None, change=None, model_pin=MODEL_PIN, approval_pin=APPROVAL_PIN, at=EVALUATION_TIME):
    return evaluate_governed_change(
        MODEL_BYTES if model is None else model,
        APPROVAL_BYTES if approval is None else approval,
        CHANGE_BYTES if change is None else change,
        model_pin,
        approval_pin,
        at,
    )


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


def statuses(result):
    return {x["claim_id"]: x["status"] for x in result.get("claims", [])}


class GovernedChangeImpactTests(unittest.TestCase):
    def setUp(self):
        self.model = json.loads(MODEL_BYTES)
        self.approval = json.loads(APPROVAL_BYTES)
        self.change = json.loads(CHANGE_BYTES)

    def pins_for(self, model=None, approval=None):
        mb = MODEL_BYTES if model is None else json_bytes(model)
        ab = APPROVAL_BYTES if approval is None else json_bytes(approval)
        return mb, ab, hashlib.sha256(mb).hexdigest(), hashlib.sha256(ab).hexdigest()

    def test_governed_substrate_change_is_scoped_and_not_requalified(self):
        result = call()
        state = statuses(result)
        self.assertEqual(result["disposition"], "IMPACT_ANALYSIS_COMPLETE_NOT_REQUALIFIED")
        self.assertEqual(state["surface_bond_performance_within_tested_envelope"], "INVALIDATED_REQUALIFICATION_REQUIRED")
        self.assertEqual(state["paw_response_within_tested_envelope"], "UNCHANGED_BY_DECLARED_CHANGE_NOT_REQUALIFIED")
        self.assertEqual(result["index_sha256"], MODEL_PIN)
        self.assertEqual(result["model_sha256"], MODEL_PIN)
        self.assertEqual(result["approval_record_sha256"], APPROVAL_PIN)

    def test_no_external_model_pin_blocks(self):
        result = call(model_pin=None)
        self.assertEqual(result["disposition"], "BLOCKED")
        self.assertIn("model_external_pin_required", result["reasons"][0])

    def test_wrong_model_pin_blocks(self):
        result = call(model_pin="0" * 64)
        self.assertEqual(result["disposition"], "BLOCKED")
        self.assertIn("model_digest_does_not_match_external_pin", result["reasons"])

    def test_wrong_approval_pin_blocks(self):
        result = call(approval_pin="0" * 64)
        self.assertEqual(result["disposition"], "BLOCKED")
        self.assertIn("approval_digest_does_not_match_external_pin", result["reasons"])

    def test_approval_record_must_bind_exact_model_digest(self):
        approval = copy.deepcopy(self.approval)
        approval["model_sha256"] = "0" * 64
        mb, ab, mp, ap = self.pins_for(approval=approval)
        result = evaluate_governed_change(mb, ab, CHANGE_BYTES, mp, ap, EVALUATION_TIME)
        self.assertEqual(result["disposition"], "BLOCKED")
        self.assertIn("approval_record_model_digest_mismatch", result["reasons"])

    def test_model_expiry_blocks(self):
        model = copy.deepcopy(self.model)
        model["expires_at"] = "2026-12-16T00:00:00Z"
        mb, ab, mp, ap = self.pins_for(model=model)
        result = evaluate_governed_change(mb, ab, CHANGE_BYTES, mp, ap, EVALUATION_TIME)
        self.assertEqual(result["disposition"], "BLOCKED")
        self.assertIn("model_not_effective_at_evaluation_time", result["reasons"])

    def test_model_future_effective_date_blocks(self):
        model = copy.deepcopy(self.model)
        model["effective_from"] = "2026-12-18T00:00:00Z"
        mb, ab, mp, ap = self.pins_for(model=model)
        result = evaluate_governed_change(mb, ab, CHANGE_BYTES, mp, ap, EVALUATION_TIME)
        self.assertEqual(result["disposition"], "BLOCKED")

    def test_stale_scope_mapping_review_blocks(self):
        model = copy.deepcopy(self.model)
        model["scope_registry"]["substrate.material_lot"]["review_due_at"] = "2026-12-16T00:00:00Z"
        mb, ab, mp, ap = self.pins_for(model=model)
        result = evaluate_governed_change(mb, ab, CHANGE_BYTES, mp, ap, EVALUATION_TIME)
        self.assertEqual(result["disposition"], "BLOCKED")
        self.assertIn("scope_mapping_review_overdue:substrate.material_lot", result["reasons"])

    def test_stale_coverage_review_blocks(self):
        model = copy.deepcopy(self.model)
        model["coverage_declaration"]["review_due_at"] = "2026-12-16T00:00:00Z"
        mb, ab, mp, ap = self.pins_for(model=model)
        result = evaluate_governed_change(mb, ab, CHANGE_BYTES, mp, ap, EVALUATION_TIME)
        self.assertEqual(result["disposition"], "BLOCKED")
        self.assertIn("coverage_review_interval_invalid_or_overdue", result["reasons"])

    def test_missing_mapping_rationale_blocks(self):
        model = copy.deepcopy(self.model)
        del model["scope_registry"]["substrate.material_lot"]["rationale_ref"]
        mb, ab, mp, ap = self.pins_for(model=model)
        result = evaluate_governed_change(mb, ab, CHANGE_BYTES, mp, ap, EVALUATION_TIME)
        self.assertEqual(result["disposition"], "BLOCKED")

    def test_missing_evidence_owner_blocks(self):
        model = copy.deepcopy(self.model)
        del model["evidence"][0]["evidence_owner_ref"]
        mb, ab, mp, ap = self.pins_for(model=model)
        result = evaluate_governed_change(mb, ab, CHANGE_BYTES, mp, ap, EVALUATION_TIME)
        self.assertEqual(result["disposition"], "BLOCKED")

    def test_missing_claim_authority_blocks(self):
        model = copy.deepcopy(self.model)
        model["claims"][0]["claim_authority_ref"] = ""
        mb, ab, mp, ap = self.pins_for(model=model)
        result = evaluate_governed_change(mb, ab, CHANGE_BYTES, mp, ap, EVALUATION_TIME)
        self.assertEqual(result["disposition"], "BLOCKED")

    def test_unknown_change_policy_cannot_be_fail_open(self):
        model = copy.deepcopy(self.model)
        model["coverage_declaration"]["unknown_change_policy"] = "ignore"
        mb, ab, mp, ap = self.pins_for(model=model)
        result = evaluate_governed_change(mb, ab, CHANGE_BYTES, mp, ap, EVALUATION_TIME)
        self.assertEqual(result["disposition"], "BLOCKED")
        self.assertIn("unknown_change_policy_must_block_all_claims", result["reasons"])

    def test_approval_quorum_not_met_blocks(self):
        approval = copy.deepcopy(self.approval)
        approval["reviewers"] = approval["reviewers"][:1]
        mb, ab, mp, ap = self.pins_for(approval=approval)
        result = evaluate_governed_change(mb, ab, CHANGE_BYTES, mp, ap, EVALUATION_TIME)
        self.assertEqual(result["disposition"], "BLOCKED")
        self.assertIn("approval_reviewer_quorum_not_met", result["reasons"])

    def test_duplicate_reviewer_blocks(self):
        approval = copy.deepcopy(self.approval)
        approval["reviewers"][1]["reviewer_ref"] = approval["reviewers"][0]["reviewer_ref"]
        mb, ab, mp, ap = self.pins_for(approval=approval)
        result = evaluate_governed_change(mb, ab, CHANGE_BYTES, mp, ap, EVALUATION_TIME)
        self.assertEqual(result["disposition"], "BLOCKED")
        self.assertIn("duplicate_reviewer_identity", result["reasons"])

    def test_required_reviewer_role_missing_blocks(self):
        approval = copy.deepcopy(self.approval)
        approval["reviewers"][1]["reviewer_role"] = "observer"
        mb, ab, mp, ap = self.pins_for(approval=approval)
        result = evaluate_governed_change(mb, ab, CHANGE_BYTES, mp, ap, EVALUATION_TIME)
        self.assertEqual(result["disposition"], "BLOCKED")
        self.assertIn("approval_reviewer_role_quorum_not_met", result["reasons"])

    def test_no_independent_reviewer_blocks(self):
        approval = copy.deepcopy(self.approval)
        for reviewer in approval["reviewers"]:
            reviewer["independent_of_model_authoring"] = False
        mb, ab, mp, ap = self.pins_for(approval=approval)
        result = evaluate_governed_change(mb, ab, CHANGE_BYTES, mp, ap, EVALUATION_TIME)
        self.assertEqual(result["disposition"], "BLOCKED")
        self.assertIn("approval_requires_independent_model_reviewer", result["reasons"])

    def test_approval_expired_blocks(self):
        approval = copy.deepcopy(self.approval)
        approval["valid_until"] = "2026-12-16T00:00:00Z"
        mb, ab, mp, ap = self.pins_for(approval=approval)
        result = evaluate_governed_change(mb, ab, CHANGE_BYTES, mp, ap, EVALUATION_TIME)
        self.assertEqual(result["disposition"], "BLOCKED")
        self.assertIn("approval_record_not_valid_at_evaluation_time", result["reasons"])

    def test_change_observed_after_evaluation_blocks(self):
        change = copy.deepcopy(self.change)
        change["observed_at"] = "2026-12-18T00:00:00Z"
        result = call(change=json_bytes(change))
        self.assertEqual(result["disposition"], "BLOCKED")
        self.assertIn("change_event_in_future", result["reasons"])

    def test_change_predating_model_baseline_blocks(self):
        change = copy.deepcopy(self.change)
        change["observed_at"] = "2026-11-30T23:59:59Z"
        result = call(change=json_bytes(change))
        self.assertEqual(result["disposition"], "BLOCKED")
        self.assertIn("change_predates_model_effective_time", result["reasons"])

    def test_unknown_change_property_blocks_both_claims(self):
        change = copy.deepcopy(self.change)
        change["changed_paths"] = ["equipment.unknown_vendor_extension"]
        result = call(change=json_bytes(change))
        self.assertEqual(result["disposition"], "BLOCKED")
        self.assertEqual(set(statuses(result).values()), {"BLOCKED_UNCLASSIFIED_CHANGE"})

    def test_declared_but_misclassified_scope_can_still_create_false_unaffected(self):
        # Deliberate counterexample: owner metadata and pins cannot prove model completeness.
        model = copy.deepcopy(self.model)
        model["scope_registry"]["substrate.material_lot"]["impact_domains"] = ["paw_biological_scope"]
        model["scope_registry"]["manual_review_only.other_property"] = copy.deepcopy(model["scope_registry"]["seed.cultivar_lot"])
        model["scope_registry"]["manual_review_only.other_property"]["impact_domains"] = ["surface_material_scope"]
        approval = copy.deepcopy(self.approval)
        approval["model_sha256"] = hashlib.sha256(json_bytes(model)).hexdigest()
        mb, ab, mp, ap = self.pins_for(model=model, approval=approval)
        result = evaluate_governed_change(mb, ab, CHANGE_BYTES, mp, ap, EVALUATION_TIME)
        self.assertEqual(result["disposition"], "IMPACT_ANALYSIS_COMPLETE_NOT_REQUALIFIED")
        state = statuses(result)
        self.assertEqual(state["surface_bond_performance_within_tested_envelope"], "UNCHANGED_BY_DECLARED_CHANGE_NOT_REQUALIFIED")
        self.assertEqual(state["paw_response_within_tested_envelope"], "INVALIDATED_REQUALIFICATION_REQUIRED")

    def test_output_binds_exact_source_change_event_and_normalized_projection_separately(self):
        result = call()
        self.assertEqual(result["change_sha256"], hashlib.sha256(CHANGE_BYTES).hexdigest())
        self.assertEqual(result["change_event_source_ref"], "SYNTHETIC-SOURCE-CHANGE-EVENT-001")
        self.assertEqual(result["change_event_source_digest"], self.change["source_digest"])
        self.assertTrue(result["normalized_change_sha256"])
        self.assertNotEqual(result["change_sha256"], result["normalized_change_sha256"])

    def test_source_approval_references_are_not_claimed_authenticated(self):
        result = call()
        self.assertEqual(result["approval_evidence_status"], "DIGEST_PIN_MATCHED_REVIEW_REFERENCES_PRESENT_NOT_AUTHENTICATED")
        self.assertEqual(result["model_ownership_status"], "DECLARED_OWNER_AND_SCOPE_REVIEW_METADATA_PRESENT_NOT_AUTHENTICATED")
        self.assertTrue(any("not_cryptographically_authenticated" in x for x in result["reasons"]))

    def test_object_key_permutation_does_not_change_impact(self):
        model = json.loads(MODEL_BYTES)
        approval = json.loads(APPROVAL_BYTES)
        mb = json.dumps(model, sort_keys=False, indent=2).encode() + b"\n"
        approval["model_sha256"] = hashlib.sha256(mb).hexdigest()
        ab = json.dumps(approval, sort_keys=False, indent=2).encode() + b"\n"
        result = evaluate_governed_change(mb, ab, CHANGE_BYTES, hashlib.sha256(mb).hexdigest(), hashlib.sha256(ab).hexdigest(), EVALUATION_TIME)
        self.assertEqual(statuses(result), statuses(call()))


if __name__ == "__main__":
    unittest.main()
