"""Trust and lifecycle gates for versioned executable skill artifacts."""

from __future__ import annotations

import json
from hashlib import sha256
from typing import Any


_REUSABLE_LICENSE_STATES = {"permitted", "attribution_required"}
_STALE_SOURCE_STATES = {"corrected", "retracted", "superseded", "unknown"}
_STALE_DEPENDENCY_STATES = {"changed", "unsupported", "unknown"}


def validate_skill_lifecycle(skill: dict[str, Any]) -> list[str]:
    """Return deterministic skill trust/lifecycle invariant violations.

    This function checks declared fields, not cryptographic signatures or
    whether a verifier is genuinely independent. Those require external trust
    and signature verification.
    """
    errors: list[str] = []
    issuer_id = skill.get("issuer", {}).get("principal_id")
    lifecycle_state = skill.get("lifecycle", {}).get("state")
    verification = skill.get("independent_verification", {})
    verification_state = verification.get("status")

    source_ids = [item.get("source_id") for item in skill.get("source_lineage", [])]
    if len(source_ids) != len(set(source_ids)):
        errors.append("source_lineage contains duplicate source_id values")

    dependency_ids = [item.get("dependency_id") for item in skill.get("tool_dependencies", [])]
    if len(dependency_ids) != len(set(dependency_ids)):
        errors.append("tool_dependencies contains duplicate dependency_id values")

    steps = [item.get("step_id") for item in skill.get("procedure", [])]
    if len(steps) != len(set(steps)):
        errors.append("procedure contains duplicate step_id values")

    tests = (
        skill.get("test_suite", {}).get("positive_controls", [])
        + skill.get("test_suite", {}).get("negative_controls", [])
    )
    test_ids = [item.get("test_id") for item in tests]
    if len(test_ids) != len(set(test_ids)):
        errors.append("test_suite contains duplicate test_id values")

    for index, case in enumerate(skill.get("test_suite", {}).get("positive_controls", [])):
        if case.get("result") == "passed" and case.get("observed_outcome") != case.get("expected_outcome"):
            errors.append(f"positive_controls[{index}] is marked passed but observed_outcome differs")

    for index, case in enumerate(skill.get("test_suite", {}).get("negative_controls", [])):
        if case.get("result") == "passed" and case.get("observed_behavior") != case.get("expected_behavior"):
            errors.append(f"negative_controls[{index}] is marked passed but did not perform expected behavior")

    stale_sources = [
        item.get("source_id")
        for item in skill.get("source_lineage", [])
        if item.get("status") in _STALE_SOURCE_STATES
    ]
    stale_dependencies = [
        item.get("dependency_id")
        for item in skill.get("tool_dependencies", [])
        if item.get("status") in _STALE_DEPENDENCY_STATES
    ]

    ledger_binding = skill.get("capability_ledger_binding", {})
    subject_identity = skill.get("subject_identity", {})
    if ledger_binding and subject_identity:
        canonical_subject = json.dumps(
            subject_identity,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        subject_digest = sha256(b"luminous:subject-identity:v1\0" + canonical_subject).hexdigest()
        if ledger_binding.get("subject_identity_sha256") != subject_digest:
            errors.append("capability ledger subject_identity_sha256 does not match the canonical subject identity")
    if ledger_binding:
        first_sequence = ledger_binding.get("first_event_sequence", 0)
        last_sequence = ledger_binding.get("last_event_sequence", 0)
        forecast_count = ledger_binding.get("forecast_count", 0)
        resolved_count = ledger_binding.get("resolved_count", 0)
        held_out_count = ledger_binding.get("held_out_count", 0)
        transfer_count = ledger_binding.get("transfer_count", 0)
        qualification_samples = ledger_binding.get("qualification_samples", 0)
        if last_sequence < first_sequence:
            errors.append("capability ledger last_event_sequence precedes first_event_sequence")
        if resolved_count > forecast_count:
            errors.append("capability ledger resolved_count exceeds forecast_count")
        if held_out_count + transfer_count > resolved_count:
            errors.append("capability ledger held_out_count plus transfer_count exceeds resolved_count")
        if qualification_samples != held_out_count + transfer_count:
            errors.append("capability ledger qualification_samples must equal held_out_count plus transfer_count")

    if lifecycle_state == "Qualified":
        if verification_state != "verified":
            errors.append("qualified skill requires independent_verification.status=verified")
        verifier_id = verification.get("verifier_id")
        if verifier_id and issuer_id and verifier_id == issuer_id:
            errors.append("qualified skill verifier_id must differ from issuer.principal_id")
        if not verification.get("receipt_sha256"):
            errors.append("qualified skill requires an independent verification receipt digest")
        if any(item.get("license", {}).get("reuse_permission") not in _REUSABLE_LICENSE_STATES for item in skill.get("source_lineage", [])):
            errors.append("qualified skill requires source reuse permission to be permitted or attribution_required")
        if stale_sources:
            errors.append("qualified skill contains corrected, retracted, superseded or unknown source lineage")
        if stale_dependencies:
            errors.append("qualified skill contains changed, unsupported or unknown tool dependencies")
        if any(case.get("result") != "passed" for case in skill.get("test_suite", {}).get("positive_controls", [])):
            errors.append("qualified skill requires every positive control to pass")
        if any(case.get("result") != "passed" for case in skill.get("test_suite", {}).get("negative_controls", [])):
            errors.append("qualified skill requires every negative control to pass")
        if skill.get("transfer", {}).get("status") != "qualified":
            errors.append("qualified skill requires held-out transfer.status=qualified")
        if not skill.get("test_suite", {}).get("test_harness_sha256"):
            errors.append("qualified skill requires a pinned test_harness_sha256")
        if any(not item.get("last_checked_at") for item in skill.get("source_lineage", [])):
            errors.append("qualified skill requires last_checked_at for every source")
        if any(not step.get("failure_handling") for step in skill.get("procedure", [])):
            errors.append("qualified skill requires failure_handling on every procedure step")
        transfer_evaluator = skill.get("transfer", {}).get("independent_evaluator_id")
        if not transfer_evaluator or transfer_evaluator == issuer_id:
            errors.append("qualified skill transfer evaluator must be present and distinct from issuer")
        minimum_resolved = ledger_binding.get("minimum_resolved", 1)
        minimum_held_out = ledger_binding.get("minimum_held_out", 1)
        if ledger_binding.get("resolved_count", 0) < minimum_resolved:
            errors.append("qualified skill does not meet capability ledger minimum_resolved")
        if ledger_binding.get("qualification_samples", 0) < minimum_resolved:
            errors.append("qualified skill does not meet capability ledger minimum qualification_samples")
        if ledger_binding.get("held_out_count", 0) < minimum_held_out:
            errors.append("qualified skill does not meet capability ledger minimum_held_out")
        if ledger_binding.get("brier_score", 1.0) > ledger_binding.get("maximum_brier_score", 0.0):
            errors.append("qualified skill exceeds capability ledger maximum_brier_score")
        if ledger_binding.get("expected_calibration_error", 1.0) > ledger_binding.get("maximum_expected_calibration_error", 0.0):
            errors.append("qualified skill exceeds capability ledger maximum_expected_calibration_error")
        if ledger_binding.get("evaluator_identity") == issuer_id:
            errors.append("qualified skill evaluator identity must differ from issuer principal_id")
        if skill.get("lifecycle", {}).get("freshness_status") != "current":
            errors.append("qualified skill requires lifecycle freshness_status=current")
        if verification_state != "verified":
            errors.append("qualified skill cannot use unverified, failed or revoked verification state")

    if skill.get("lifecycle", {}).get("freshness_status") == "stale" and not stale_sources and not stale_dependencies:
        errors.append("stale skill requires at least one stale source or dependency marker")

    if lifecycle_state == "Suspended" and not skill.get("lifecycle", {}).get("revocation_records"):
        errors.append("suspended skill requires at least one revocation record")

    if verification_state == "revoked" and lifecycle_state not in ("Suspended", "Retired"):
        errors.append("revoked verification requires suspended or retired lifecycle state")

    return sorted(set(errors))


def validate_skill(skill: dict[str, Any]) -> list[str]:
    """Validate the skill's state-specific safety invariants."""
    return validate_skill_lifecycle(skill)
