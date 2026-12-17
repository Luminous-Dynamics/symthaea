"""Trust and lifecycle gates for versioned executable skill artifacts."""

from __future__ import annotations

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

    if lifecycle_state == "trusted":
        if verification_state != "verified":
            errors.append("trusted skill requires independent_verification.status=verified")
        verifier_id = verification.get("verifier_id")
        if verifier_id and issuer_id and verifier_id == issuer_id:
            errors.append("trusted skill verifier_id must differ from issuer.principal_id")
        if not verification.get("receipt_sha256"):
            errors.append("trusted skill requires an independent verification receipt digest")
        if any(item.get("status") not in _REUSABLE_LICENSE_STATES for item in skill.get("source_lineage", [])):
            errors.append("trusted skill requires source reuse permission to be permitted or attribution_required")
        if stale_sources:
            errors.append("trusted skill contains corrected, retracted, superseded or unknown source lineage")
        if stale_dependencies:
            errors.append("trusted skill contains changed, unsupported or unknown tool dependencies")
        if any(case.get("result") != "passed" for case in skill.get("test_suite", {}).get("positive_controls", [])):
            errors.append("trusted skill requires every positive control to pass")
        if any(case.get("result") != "passed" for case in skill.get("test_suite", {}).get("negative_controls", [])):
            errors.append("trusted skill requires every negative control to pass")
        if skill.get("transfer", {}).get("status") != "qualified":
            errors.append("trusted skill requires held-out transfer.status=qualified")
        if verification_state != "verified":
            errors.append("trusted skill cannot use unverified, failed or revoked verification state")

    if lifecycle_state == "stale" and not stale_sources and not stale_dependencies:
        errors.append("stale skill requires at least one stale source or dependency marker")

    if lifecycle_state == "revoked" and not skill.get("lifecycle", {}).get("revocation_records"):
        errors.append("revoked skill requires at least one revocation record")

    if verification_state == "revoked" and lifecycle_state not in ("revoked", "quarantined", "superseded"):
        errors.append("revoked verification requires revoked, quarantined or superseded lifecycle state")

    return sorted(set(errors))


def validate_skill(skill: dict[str, Any]) -> list[str]:
    """Validate the skill's state-specific safety invariants."""
    return validate_skill_lifecycle(skill)
