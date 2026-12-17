import sys, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"tools"))
from pdom_preflight_v0_3 import evaluate

def stage(sid="plasma",family="luminous:plasma",inputs=None,out="state-1",deps=None):
    return {"stage_id":sid,"process_family_ref":family,"process_revision":"r1",
            "input_state_refs":inputs or ["state-0"],"output_state_ref":out,
            "depends_on":deps or [],"configuration_ref":"config-"+sid,"evidence_receipt_ref":"evidence-"+sid}

def base(domain="surface_engineering",mode="direct_nonthermal_plasma"):
    return {
      "passport_id":"synthetic-001","schema_version":"0.3","maturity":"instrumented_observation",
      "application_domain":domain,"application_profile":"profile-v1",
      "process_identity":{"process_family_ref":"luminous:plasma","process_revision":"r1","mode":mode},
      "equipment_and_calibration":{"equipment_id":"reactor-1","equipment_revision":"r1","calibration_refs":["cal-1"]},
      "matrix_or_substrate":{"identity_ref":"matrix-A","lot_or_batch_id":"lot-1"},
      "process_trace":{"trace_artifact_ref":"trace-1"},
      "energy_measurement":{"measurement_status":"measured_input_only","method_ref":"energy-method","uncertainty_ref":"energy-uncertainty"},
      "exposure_and_dose":{"dose_model_ref":"dose-v1","dose_status":"measured_target_normalized","spatial_distribution_ref":"dose-map","target_normalization_ref":"target-ref"},
      "process_chain":{"composition_mode":"single_stage","stages":[stage()],"result_state_ref":"state-1"},
      "outcome_methods":{"primary_endpoint_id":"primary","method_qualified_receipt_ref":"method","analysis_plan_ref":"analysis","result_receipt_ref":"result"},
      "study_design":{"preregistration_ref":"prereg","independent_cluster_id":"lot-1","control_arms":["untreated","incumbent"]},
      "safety_byproducts_and_waste":{"risk_assessment_ref":"risk","byproduct_plan_ref":"byproducts","waste_route_ref":"waste","potable_water_claim":False,"occupied_space_claim":False,"food_safety_claim":False},
      "provenance":{"source_head":"head","fixture_digest":"fixture","schema_digest":"schema"},
      "claim_ceiling":{"claim_class":"descriptive","non_claims":["not physically qualified"]}
    }

def paw():
    p=base("agriculture","plasma_activated_liquid")
    p["exposure_and_dose"].update({"chemistry_at_application_ref":"chemistry","species_assay_refs":["H2O2","NO2","NO3"],"storage_history_ref":"storage"})
    p["biological_redox_exposure"]={
      "descriptor_status":"recorded_complete_context",
      "chemical_input":{"measurement_state":"measured","species_panel_ref":"species","amounts_per_target_ref":"amounts","assay_uncertainty_ref":"uncertainty"},
      "kinetics":{"measurement_state":"measured","concentration_time_profile_ref":"time-profile","application_time_measurement_ref":"application-measurement","storage_history_ref":"storage"},
      "accessibility":{"measurement_state":"measured","delivery_geometry_ref":"geometry","target_amount_or_flux_ref":"target-amount","accessibility_context_ref":"accessibility"},
      "baseline_state":{"measurement_state":"measured","organism_identity_ref":"cultivar","lot_and_stage_ref":"lot-stage","pretreatment_state_ref":"baseline"},
      "non_scalar_interpretation_ref":"C-K-A-B-is-not-a-universal-scalar"}
    return p

def pfas():
    p=base("pfas_treatment","hybrid_or_multistage")
    p["exposure_and_dose"].update({"chemistry_at_application_ref":"feed-chemistry","species_assay_refs":["PFAS-assay"],"storage_history_ref":"feed-storage"})
    p["process_chain"]={"composition_mode":"multi_stage","stages":[
      stage("plasma","luminous:plasma-fragmentation",["concentrated-feed"],"short-chain",[]),
      stage("bdd","luminous:electrochemical-polish",["short-chain"],"treated-residual",["plasma"])
    ],"result_state_ref":"treated-residual"}
    p["transformation_accounting"]={"parent_compound_results_ref":"parent","transformation_products_ref":"products","fluorine_inventory_ref":"fluorine","mass_balance_analysis_ref":"mass-balance","residual_toxicity_ref":"toxicity"}
    return p

class PdomV03Tests(unittest.TestCase):
    def test_surface_structural_not_qualified(self):
        self.assertEqual(evaluate(base())[0],"STRUCTURALLY_COMPLETE_NOT_QUALIFIED")
    def test_brd_c_k_a_b_context(self):
        self.assertEqual(evaluate(paw())[0],"STRUCTURALLY_COMPLETE_NOT_QUALIFIED")
    def test_paw_missing_dose_blocks(self):
        p=paw(); p["exposure_and_dose"]["dose_status"]="process_proxy_only"
        self.assertEqual(evaluate(p)[0],"BLOCKED")
    def test_paw_partial_brd_blocks(self):
        p=paw(); p["biological_redox_exposure"]["descriptor_status"]="partial_context"
        self.assertEqual(evaluate(p)[0],"BLOCKED")
    def test_potable_claim_rejected(self):
        p=base("water_treatment"); p["safety_byproducts_and_waste"]["potable_water_claim"]=True
        self.assertEqual(evaluate(p)[0],"REJECTED")
    def test_pfas_two_stage_structural(self):
        self.assertEqual(evaluate(pfas())[0],"STRUCTURALLY_COMPLETE_NOT_QUALIFIED")
    def test_pfas_missing_fluorine_blocks(self):
        p=pfas(); p["transformation_accounting"].pop("fluorine_inventory_ref")
        self.assertEqual(evaluate(p)[0],"BLOCKED")
    def test_duplicate_stage_ids_rejected(self):
        p=pfas(); p["process_chain"]["stages"][1]["stage_id"]="plasma"
        self.assertEqual(evaluate(p)[0],"REJECTED")
    def test_state_handoff_mismatch_rejected(self):
        p=pfas(); p["process_chain"]["stages"][1]["input_state_refs"]=["unrelated"]
        self.assertEqual(evaluate(p)[0],"REJECTED")
    def test_dependency_cycle_rejected(self):
        p=pfas(); p["process_chain"]["stages"][0]["depends_on"]=["bdd"]
        p["process_chain"]["stages"][0]["input_state_refs"]=["treated-residual"]
        self.assertEqual(evaluate(p)[0],"REJECTED")
    def test_unvalidated_proxy_blocks(self):
        p=base(); p["exposure_and_dose"]["dose_status"]="qualified_proxy_with_validation"
        self.assertEqual(evaluate(p)[0],"BLOCKED")
    def test_production_maturity_blocks(self):
        p=base(); p["maturity"]="production_qualified"
        self.assertEqual(evaluate(p)[0],"BLOCKED")
    def test_superiority_requires_cebstat(self):
        p=base(); p["claim_ceiling"]["claim_class"]="superiority"
        self.assertEqual(evaluate(p)[0],"BLOCKED")
    def test_invalid_dependency_shape_blocks_without_crashing(self):
        p=pfas(); p["process_chain"]["stages"][1]["depends_on"]=None
        disposition,reasons=evaluate(p)
        self.assertEqual(disposition,"BLOCKED")
        self.assertIn("stage_1_depends_on_must_be_array",reasons)

    def test_pfas_result_state_mismatch_rejected(self):
        p=pfas(); p["process_chain"]["result_state_ref"]="wrong"
        self.assertEqual(evaluate(p)[0],"REJECTED")

if __name__=="__main__": unittest.main()
