"""PDOM v0.3 structural reference evaluator; never a physical qualification engine."""
from __future__ import annotations
from collections import Counter
from typing import Any

ROOT_REQUIRED = {
    "passport_id", "schema_version", "maturity", "application_domain", "application_profile",
    "process_identity", "equipment_and_calibration", "matrix_or_substrate", "process_trace",
    "energy_measurement", "exposure_and_dose", "process_chain", "outcome_methods",
    "study_design", "safety_byproducts_and_waste", "provenance", "claim_ceiling",
}
MEASURED_DOSE = {"measured_target_normalized", "qualified_proxy_with_validation"}
COMPARATIVE = {"matched_comparison", "non_inferiority", "superiority", "pareto_dominance"}

def _text(v: Any) -> bool:
    return isinstance(v, str) and bool(v.strip())

def _list(v: Any) -> bool:
    return isinstance(v, list) and len(v) > 0

def _brd(brd: Any) -> list[str]:
    if not isinstance(brd, dict):
        return ["biological_redox_exposure_missing"]
    errors=[]
    if brd.get("descriptor_status") != "recorded_complete_context":
        errors.append("biological_redox_descriptor_not_complete")
    requirements={
        "chemical_input":("species_panel_ref","amounts_per_target_ref","assay_uncertainty_ref"),
        "kinetics":("concentration_time_profile_ref","application_time_measurement_ref","storage_history_ref"),
        "accessibility":("delivery_geometry_ref","target_amount_or_flux_ref","accessibility_context_ref"),
        "baseline_state":("organism_identity_ref","lot_and_stage_ref","pretreatment_state_ref"),
    }
    for group,fields in requirements.items():
        part=brd.get(group)
        if not isinstance(part,dict):
            errors.append(f"brd_{group}_missing")
            continue
        state=part.get("measurement_state")
        if state=="measured":
            for field in fields:
                if not _text(part.get(field)):
                    errors.append(f"brd_{group}_{field}_missing")
        elif state in ("explicitly_unmeasured_with_reason","not_applicable_with_reason"):
            if not _text(part.get("limitation_or_reason")):
                errors.append(f"brd_{group}_limitation_or_reason_missing")
        else:
            errors.append(f"brd_{group}_measurement_state_missing")
    if not _text(brd.get("non_scalar_interpretation_ref")):
        errors.append("brd_non_scalar_interpretation_missing")
    return errors

def _chain(chain: dict) -> tuple[list[str],list[str]]:
    blocked=[]; rejected=[]; dependency_shape_incomplete=False
    mode=chain.get("composition_mode"); stages=chain.get("stages")
    if mode not in ("single_stage","multi_stage"):
        return blocked,["process_chain_mode_missing_or_unknown"]
    if not isinstance(stages,list) or not stages:
        return ["process_chain_stages_missing"],rejected
    if mode=="single_stage" and len(stages)!=1:
        rejected.append("single_stage_chain_must_have_exactly_one_stage")
    if mode=="multi_stage" and len(stages)<2:
        blocked.append("multi_stage_chain_requires_at_least_two_stages")
    ids=[]
    for i,s in enumerate(stages):
        if not isinstance(s,dict):
            blocked.append(f"stage_{i}_must_be_object"); continue
        sid=s.get("stage_id")
        if not _text(sid):
            blocked.append(f"stage_{i}_id_missing")
        else: ids.append(sid)
        for field in ("process_family_ref","process_revision","output_state_ref","configuration_ref","evidence_receipt_ref"):
            if not _text(s.get(field)): blocked.append(f"stage_{i}_{field}_missing")
        if not _list(s.get("input_state_refs")): blocked.append(f"stage_{i}_input_state_refs_missing")
        if not isinstance(s.get("depends_on",[]),list):
            blocked.append(f"stage_{i}_depends_on_must_be_array")
            dependency_shape_incomplete=True
        elif any(not _text(dep) for dep in s.get("depends_on",[])):
            rejected.append(f"stage_{i}_dependency_ref_must_be_nonempty_string")
    if len(ids)!=len(stages):
        return blocked,rejected
    counts=Counter(ids)
    if any(n>1 for n in counts.values()): rejected.append("duplicate_process_stage_id")
    outs=[s.get("output_state_ref") for s in stages]
    if any(not _text(x) for x in outs): blocked.append("process_stage_output_state_ref_missing_or_invalid")
    elif len(outs)!=len(set(outs)): rejected.append("duplicate_process_output_state_ref")
    known=set(ids); byid={s["stage_id"]:s for s in stages}
    for s in stages:
        sid=s["stage_id"]; deps=s.get("depends_on",[]); inputs=s.get("input_state_refs",[])
        if not isinstance(deps,list):
            continue
        if any(not _text(dep) for dep in deps):
            rejected.append(f"stage_{sid}_dependency_ref_must_be_nonempty_string")
            continue
        if not isinstance(inputs,list):
            blocked.append(f"stage_{sid}_input_state_refs_must_be_array")
            continue
        if sid in deps: rejected.append(f"stage_{sid}_self_dependency")
        if len(deps)!=len(set(deps)): rejected.append(f"stage_{sid}_duplicate_dependency")
        for dep in deps:
            if dep not in known: rejected.append(f"stage_{sid}_unknown_dependency:{dep}")
            elif byid[dep].get("output_state_ref") not in inputs:
                rejected.append(f"stage_{sid}_input_does_not_match_dependency_output:{dep}")
        if s.get("output_state_ref") in inputs:
            rejected.append(f"stage_{sid}_input_output_state_identity_collision")
    visiting=set(); visited=set()
    def visit(node):
        if node in visiting: return True
        if node in visited: return False
        visiting.add(node)
        deps=byid[node].get("depends_on",[])
        if not isinstance(deps,list):
            visiting.remove(node); visited.add(node); return False
        for dep in deps:
            if _text(dep) and dep in known and visit(dep): return True
        visiting.remove(node); visited.add(node); return False
    if any(visit(sid) for sid in ids if sid not in visited):
        rejected.append("process_chain_dependency_cycle")
    if not dependency_shape_incomplete:
        sinks=[s for s in stages if not any(s["stage_id"] in (x.get("depends_on") or []) for x in stages)]
        if len(sinks)!=1: rejected.append("process_chain_must_have_one_terminal_stage")
        elif chain.get("result_state_ref")!=sinks[0].get("output_state_ref"):
            rejected.append("process_chain_result_state_mismatch")
    if mode=="single_stage" and stages[0].get("depends_on",[])!=[]:
        rejected.append("single_stage_must_not_have_dependencies")
    return blocked,rejected

def evaluate(doc: Any) -> tuple[str,list[str]]:
    if not isinstance(doc,dict): return "REJECTED",["root_must_be_object"]
    missing=sorted(ROOT_REQUIRED-set(doc))
    if missing: return "BLOCKED",[f"missing_required:{k}" for k in missing]
    if doc.get("schema_version")!="0.3": return "REJECTED",["unsupported_schema_version"]
    nested=("process_identity","equipment_and_calibration","matrix_or_substrate","process_trace",
            "energy_measurement","exposure_and_dose","process_chain","outcome_methods",
            "study_design","safety_byproducts_and_waste","provenance","claim_ceiling")
    bad=[k for k in nested if not isinstance(doc.get(k),dict)]
    if bad: return "REJECTED",[f"nested_object_required:{k}" for k in bad]
    safety=doc["safety_byproducts_and_waste"]
    if any(safety.get(k) is True for k in ("occupied_space_claim","potable_water_claim","food_safety_claim")):
        return "REJECTED",["prohibited_domestic_or_food_claim_in_research_passport"]
    if doc.get("maturity")=="production_qualified":
        return "BLOCKED",["production_qualification_requires_external_authority_and_independent_release"]
    claim=doc["claim_ceiling"].get("claim_class")
    if claim in COMPARATIVE: return "BLOCKED",["comparative_claim_requires_CEB_STAT_review"]
    if claim not in ("design_only","descriptive"): return "REJECTED",["unknown_or_unsupported_claim_class"]
    errors=[]; rejects=[]
    p=doc["process_identity"]; e=doc["equipment_and_calibration"]; m=doc["matrix_or_substrate"]
    t=doc["process_trace"]; en=doc["energy_measurement"]; x=doc["exposure_and_dose"]
    o=doc["outcome_methods"]; d=doc["study_design"]; pr=doc["provenance"]; chain=doc["process_chain"]
    mode=p.get("mode"); domain=doc.get("application_domain")
    if not _text(p.get("process_family_ref")) or not _text(p.get("process_revision")): errors.append("process_identity_missing")
    if mode not in ("direct_nonthermal_plasma","plasma_activated_liquid","hybrid_or_multistage"): errors.append("process_mode_missing_or_unknown")
    if not _text(e.get("equipment_id")) or not _text(e.get("equipment_revision")) or not _list(e.get("calibration_refs")): errors.append("equipment_or_calibration_missing")
    if not _text(m.get("identity_ref")) or not _text(m.get("lot_or_batch_id")): errors.append("matrix_or_lot_identity_missing")
    if not _text(t.get("trace_artifact_ref")): errors.append("process_trace_missing")
    if en.get("measurement_status") not in ("measured_input_only","measured_coupled_energy"): errors.append("energy_not_measured")
    if not _text(en.get("method_ref")) or not _text(en.get("uncertainty_ref")): errors.append("energy_method_or_uncertainty_missing")
    if not _text(x.get("dose_model_ref")): errors.append("dose_model_missing")
    if x.get("dose_status") not in MEASURED_DOSE: errors.append("delivered_dose_not_measured_or_validated")
    if x.get("dose_status")=="qualified_proxy_with_validation" and not _text(x.get("validation_receipt_ref")): errors.append("qualified_dose_proxy_validation_receipt_missing")
    if mode in ("plasma_activated_liquid","hybrid_or_multistage"):
        for key in ("chemistry_at_application_ref","species_assay_refs","storage_history_ref"):
            v=x.get(key); good=_list(v) if key=="species_assay_refs" else _text(v)
            if not good: errors.append(f"paw_{key}_missing")
        if x.get("dose_status")!="measured_target_normalized": errors.append("paw_requires_measured_target_normalized_dose")
    cb,cr=_chain(chain); errors.extend(cb); rejects.extend(cr)
    if mode=="hybrid_or_multistage" and chain.get("composition_mode")!="multi_stage": rejects.append("hybrid_process_requires_multistage_chain")
    if mode!="hybrid_or_multistage" and chain.get("composition_mode")=="multi_stage": rejects.append("multistage_chain_requires_hybrid_or_multistage_process_mode")
    if not _text(o.get("primary_endpoint_id")) or not _text(o.get("method_qualified_receipt_ref")): errors.append("method_qualified_primary_endpoint_missing")
    if not _text(o.get("analysis_plan_ref")) or not _text(o.get("result_receipt_ref")): errors.append("analysis_or_result_receipt_missing")
    if not _text(d.get("preregistration_ref")) or not _text(d.get("independent_cluster_id")): errors.append("preregistration_or_cluster_missing")
    if not _list(d.get("control_arms")): errors.append("comparators_missing")
    for k in ("risk_assessment_ref","byproduct_plan_ref","waste_route_ref"):
        if not _text(safety.get(k)): errors.append(f"safety_reference_missing:{k}")
    for k in ("source_head","fixture_digest","schema_digest"):
        if not _text(pr.get(k)): errors.append(f"provenance_reference_missing:{k}")
    if domain=="agriculture": errors.extend(_brd(doc.get("biological_redox_exposure")))
    if domain=="pfas_treatment":
        a=doc.get("transformation_accounting")
        if not isinstance(a,dict): errors.append("pfas_transformation_accounting_missing")
        else:
            for k in ("parent_compound_results_ref","transformation_products_ref","fluorine_inventory_ref","mass_balance_analysis_ref","residual_toxicity_ref"):
                if not _text(a.get(k)): errors.append(f"pfas_accounting_{k}_missing")
    if rejects: return "REJECTED",sorted(set(rejects))
    if errors: return "BLOCKED",sorted(set(errors))
    return "STRUCTURALLY_COMPLETE_NOT_QUALIFIED",[
        "structural_contract_only_physical_chemical_biological_safety_and_regulatory_qualification_not_assessed",
        "evidence_references_are_not_authenticated_by_this_checker"
    ]
