import unittest
from tools.pdom_preflight import evaluate

def passport():
    return {
        "passport_id":"fixture-001",
        "schema_version":"0.2",
        "maturity":"instrumented_observation",
        "application_profile":"surface-coupon-research",
        "process_identity":{"process_family_ref":"luminous:surface-plasma","process_revision":"r1","mode":"direct_nonthermal_plasma"},
        "equipment_and_calibration":{"equipment_id":"demo-rig","calibration_refs":["cal-1"]},
        "matrix_or_substrate":{"identity_ref":"polymer-A","lot_or_batch_id":"lot-1"},
        "process_trace":{"trace_artifact_ref":"trace-1"},
        "energy_measurement":{"measurement_status":"measured_input_only","method_ref":"energy-method","uncertainty_ref":"energy-uncertainty"},
        "exposure_and_dose":{"dose_model_ref":"direct-cap-dose-v1","delivered_dose_status":"process_proxy_only"},
        "outcome_methods":{"primary_endpoint_id":"bond-strength","method_qualified_receipt_ref":"receipt-1","analysis_plan_ref":"plan-1","result_receipt_ref":"result-1"},
        "study_design":{"preregistration_ref":"prereg-1","independent_cluster_id":"lot-1","control_arms":["untreated","incumbent"]},
        "safety_byproducts_and_waste":{"risk_assessment_ref":"risk-1","byproduct_plan_ref":"byproduct-1","waste_route_ref":"waste-1"},
        "provenance":{"source_head":"sha","fixture_digest":"sha","schema_digest":"sha"},
        "claim_ceiling":{"claim_class":"descriptive","non_claims":["not physically qualified"]}
    }

class PdomPreflightTests(unittest.TestCase):
    def test_complete_is_not_qualified(self):
        disposition, _ = evaluate(passport())
        self.assertEqual(disposition, "STRUCTURALLY_COMPLETE_NOT_QUALIFIED")

    def test_missing_calibration_blocks(self):
        p = passport()
        p["equipment_and_calibration"]["calibration_refs"] = []
        disposition, reasons = evaluate(p)
        self.assertEqual(disposition, "BLOCKED")
        self.assertIn("equipment_or_calibration_missing", reasons)

    def test_paw_requires_species_and_application_chemistry(self):
        p = passport()
        p["process_identity"]["mode"] = "plasma_activated_liquid"
        p["exposure_and_dose"]["delivered_dose_status"] = "process_proxy_only"
        disposition, reasons = evaluate(p)
        self.assertEqual(disposition, "BLOCKED")
        self.assertIn("target_normalized_dose_missing", reasons)
        self.assertIn("species_specific_assays_missing", reasons)
        self.assertIn("chemistry_at_application_missing", reasons)

    def test_prohibited_claim_rejected(self):
        p = passport()
        p["safety_byproducts_and_waste"]["potable_water_claim"] = True
        disposition, _ = evaluate(p)
        self.assertEqual(disposition, "REJECTED")

    def test_superiority_requires_canonical_statistics_review(self):
        p = passport()
        p["claim_ceiling"]["claim_class"] = "superiority"
        disposition, reasons = evaluate(p)
        self.assertEqual(disposition, "BLOCKED")
        self.assertIn("comparative_claim_requires_CEB_STAT_review", reasons)

    def test_missing_waste_route_blocks(self):
        p = passport()
        p["safety_byproducts_and_waste"].pop("waste_route_ref")
        disposition, reasons = evaluate(p)
        self.assertEqual(disposition, "BLOCKED")
        self.assertIn("safety_reference_missing:waste_route_ref", reasons)

    def test_wrong_schema_rejected(self):
        p = passport()
        p["schema_version"] = "0.1"
        disposition, _ = evaluate(p)
        self.assertEqual(disposition, "REJECTED")

if __name__ == "__main__":
    unittest.main()
