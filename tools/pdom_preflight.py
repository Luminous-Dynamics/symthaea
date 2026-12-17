#!/usr/bin/env python3
"""Structural preflight for PDOM passports; never a physical qualification engine."""
from __future__ import annotations
import json
import sys
from pathlib import Path

REQUIRED_ROOT = {
    "passport_id", "schema_version", "maturity", "application_profile",
    "process_identity", "equipment_and_calibration", "matrix_or_substrate",
    "process_trace", "energy_measurement", "exposure_and_dose",
    "outcome_methods", "study_design", "safety_byproducts_and_waste",
    "provenance", "claim_ceiling",
}
COMPARATIVE_CLAIMS = {"matched_comparison", "non_inferiority", "superiority", "pareto_dominance"}

def _has_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())

def evaluate(doc: dict) -> tuple[str, list[str]]:
    missing = sorted(REQUIRED_ROOT - set(doc))
    if missing:
        return "BLOCKED", [f"missing_required:{key}" for key in missing]
    if doc.get("schema_version") != "0.2":
        return "REJECTED", ["unsupported_schema_version"]

    nested = (
        "process_identity", "equipment_and_calibration", "matrix_or_substrate",
        "process_trace", "energy_measurement", "exposure_and_dose",
        "outcome_methods", "study_design", "safety_byproducts_and_waste",
        "provenance", "claim_ceiling",
    )
    malformed = [key for key in nested if not isinstance(doc.get(key), dict)]
    if malformed:
        return "REJECTED", [f"nested_object_required:{key}" for key in malformed]

    safety = doc["safety_byproducts_and_waste"]
    prohibited = ("occupied_space_claim", "potable_water_claim", "food_safety_claim")
    if any(safety.get(key) is True for key in prohibited):
        return "REJECTED", ["prohibited_claim_in_pdom_v0_2"]

    # This preflight cannot adjudicate comparative claims. The canonical
    # CEB-STAT owner must qualify the design, inference and claim class.
    claim_class = doc["claim_ceiling"].get("claim_class")
    if claim_class in COMPARATIVE_CLAIMS:
        return "BLOCKED", ["comparative_claim_requires_CEB_STAT_review"]
    if claim_class not in ("design_only", "descriptive"):
        return "REJECTED", ["unknown_or_unsupported_claim_class"]

    errors: list[str] = []
    process = doc["process_identity"]
    equipment = doc["equipment_and_calibration"]
    matrix = doc["matrix_or_substrate"]
    trace = doc["process_trace"]
    energy = doc["energy_measurement"]
    exposure = doc["exposure_and_dose"]
    outcomes = doc["outcome_methods"]
    study = doc["study_design"]
    provenance = doc["provenance"]

    if not _has_text(process.get("process_family_ref")) or not _has_text(process.get("process_revision")):
        errors.append("process_identity_missing")
    if process.get("mode") not in ("direct_nonthermal_plasma", "plasma_activated_liquid", "hybrid_or_multistage"):
        errors.append("process_mode_missing_or_unknown")
    if not _has_text(equipment.get("equipment_id")) or not equipment.get("calibration_refs"):
        errors.append("equipment_or_calibration_missing")
    if not _has_text(matrix.get("identity_ref")) or not _has_text(matrix.get("lot_or_batch_id")):
        errors.append("matrix_or_lot_identity_missing")
    if not _has_text(trace.get("trace_artifact_ref")):
        errors.append("process_trace_missing")
    if energy.get("measurement_status") not in ("measured_input_only", "measured_coupled_energy"):
        errors.append("energy_not_measured")
    if not _has_text(energy.get("method_ref")) or not _has_text(energy.get("uncertainty_ref")):
        errors.append("energy_method_or_uncertainty_missing")
    if not _has_text(exposure.get("dose_model_ref")):
        errors.append("dose_model_missing")

    if process.get("mode") in ("plasma_activated_liquid", "hybrid_or_multistage"):
        if exposure.get("delivered_dose_status") != "measured_target_normalized_dose":
            errors.append("target_normalized_dose_missing")
        if not _has_text(exposure.get("chemistry_at_application_ref")):
            errors.append("chemistry_at_application_missing")
        if not exposure.get("species_assay_refs"):
            errors.append("species_specific_assays_missing")
        if not _has_text(exposure.get("storage_history_ref")):
            errors.append("storage_history_missing")

    if not _has_text(outcomes.get("primary_endpoint_id")) or not _has_text(outcomes.get("method_qualified_receipt_ref")):
        errors.append("method_qualified_primary_endpoint_missing")
    if not _has_text(outcomes.get("analysis_plan_ref")) or not _has_text(outcomes.get("result_receipt_ref")):
        errors.append("analysis_or_result_receipt_missing")
    if not _has_text(study.get("preregistration_ref")) or not _has_text(study.get("independent_cluster_id")):
        errors.append("preregistration_or_cluster_missing")
    if not study.get("control_arms"):
        errors.append("comparators_missing")

    safety_refs = ("risk_assessment_ref", "byproduct_plan_ref", "waste_route_ref")
    for key in safety_refs:
        if not _has_text(safety.get(key)):
            errors.append(f"safety_reference_missing:{key}")

    provenance_refs = ("source_head", "fixture_digest", "schema_digest")
    for key in provenance_refs:
        if not _has_text(provenance.get(key)):
            errors.append(f"provenance_reference_missing:{key}")

    if errors:
        return "BLOCKED", errors
    return "STRUCTURALLY_COMPLETE_NOT_QUALIFIED", [
        "physical_chemical_biological_safety_and_regulatory_qualification_not_assessed"
    ]

def main() -> int:
    if len(sys.argv) != 2:
        print("usage: pdom_preflight.py PASSPORT.json", file=sys.stderr)
        return 2
    path = Path(sys.argv[1])
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(json.dumps({"disposition": "REJECTED", "reasons": [f"invalid_json:{exc}"]}, indent=2))
        return 1
    if not isinstance(doc, dict):
        print(json.dumps({"disposition": "REJECTED", "reasons": ["root_must_be_object"]}, indent=2))
        return 1
    disposition, reasons = evaluate(doc)
    print(json.dumps({"passport": str(path), "disposition": disposition, "reasons": reasons}, indent=2))
    return 0 if disposition == "STRUCTURALLY_COMPLETE_NOT_QUALIFIED" else 1

if __name__ == "__main__":
    raise SystemExit(main())
