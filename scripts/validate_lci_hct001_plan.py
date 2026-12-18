#!/usr/bin/env python3
"""Fail-closed structural validator for the HCT-001 draft plan template.

This checks protocol-template invariants only. It does not authorize research,
validate ethics approval, certify data custody, or validate study outcomes.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

EXPECTED_CONDITIONS = ["HUMAN_ONLY", "OPEN_AI", "THINK_FIRST_AI", "LCI"]
EXPECTED_TIMEPOINTS = [
    "T0_baseline",
    "intervention",
    "T1_immediate",
    "T2_delayed_unaided",
    "T3_optional_retention",
]
REQUIRED_PROHIBITED_REUSE = {
    "VART_confirmatory_fixtures",
    "VART_spent_seeds",
    "VART_outcomes",
    "VART_hidden_material",
    "ART_EYE_or_GWE_outcomes_as_human_learning_evidence",
}
REQUIRED_TOP_LEVEL = {
    "schema_version",
    "experiment_id",
    "title",
    "status",
    "execution_authorized",
    "confirmatory_execution_authorized",
    "claim_authorized",
    "independent_ethics_review",
    "repository_sources",
    "conditions",
    "primary_efficacy_outcome",
    "primary_contrast",
    "secondary_contrasts",
    "power_design",
    "primary_population_guardrail",
    "candidate_smallest_effect_size_of_interest_sd",
    "candidate_diversity_noninferiority_margin_sd",
    "candidate_thresholds_status",
    "timepoints",
    "intervention_duration_sessions",
    "delayed_transfer_window_days",
    "pilot",
    "randomization",
    "resource_matching",
    "prohibited_reuse",
    "data_governance",
    "claim_ceiling",
    "notes",
}


class PlanValidationError(ValueError):
    """Raised when a plan violates a frozen template invariant."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PlanValidationError(message)


def validate_plan(plan: dict[str, Any]) -> None:
    """Validate a draft HCT-001 template without granting authorization."""
    _require(isinstance(plan, dict), "plan must be a JSON object")
    missing = REQUIRED_TOP_LEVEL - plan.keys()
    _require(not missing, f"missing required fields: {', '.join(sorted(missing))}")

    _require(plan["schema_version"] == "lci.hct001.plan.v1", "unsupported schema_version")
    _require(plan["experiment_id"] == "HCT-001", "experiment_id must be HCT-001")
    _require(plan["status"] == "protocol_draft_not_preregistered", "template must remain a non-preregistered draft")

    for field in ("execution_authorized", "confirmatory_execution_authorized", "claim_authorized"):
        _require(type(plan[field]) is bool, f"{field} must be boolean")
        _require(plan[field] is False, f"{field} must remain false in this draft template")

    ethics = plan["independent_ethics_review"]
    _require(isinstance(ethics, dict), "independent_ethics_review must be an object")
    _require(ethics.get("status") == "not_started", "ethics review must not be represented as complete in this template")
    _require(ethics.get("approval_reference") is None, "approval_reference must be null until independently documented")

    sources = plan["repository_sources"]
    _require(isinstance(sources, dict), "repository_sources must be an object")
    for key, repository in {
        "symthaea": "Luminous-Dynamics/symthaea",
        "mycelix": "Luminous-Dynamics/mycelix",
        "symtropy": "Luminous-Dynamics/symtropy",
        "sol_atlas": "Luminous-Dynamics/sol-atlas-leptos",
    }.items():
        item = sources.get(key)
        _require(isinstance(item, dict), f"repository_sources.{key} must be an object")
        _require(item.get("repository") == repository, f"repository_sources.{key} repository mismatch")
        head = item.get("head")
        if head is not None:
            _require(
                isinstance(head, str)
                and len(head) == 40
                and all(c in "0123456789abcdef" for c in head),
                f"repository_sources.{key}.head must be a full lowercase SHA-1 or null",
            )

    _require(plan["conditions"] == EXPECTED_CONDITIONS, "conditions must contain the four frozen study arms in order")
    _require(plan["primary_efficacy_outcome"] == "delayed_unaided_transfer", "primary efficacy outcome cannot be changed in this template")
    _require(plan["primary_contrast"] == "LCI_vs_THINK_FIRST_AI", "primary contrast must compare LCI with THINK_FIRST_AI")
    _require(
        plan["secondary_contrasts"] == [
            "THINK_FIRST_AI_vs_OPEN_AI",
            "LCI_vs_OPEN_AI",
            "LCI_vs_HUMAN_ONLY",
        ],
        "secondary contrasts must preserve the preregistered comparison order",
    )
    power_design = plan["power_design"]
    _require(isinstance(power_design, dict), "power_design must be an object")
    _require(
        power_design.get("primary_effect_size_sd") == plan["candidate_smallest_effect_size_of_interest_sd"],
        "power design SESOI must match the provisional candidate threshold",
    )
    _require(power_design.get("target_power") == 0.9, "target power must remain at 90%")
    _require(power_design.get("primary_alpha_two_sided") == 0.05, "primary alpha must remain explicit")
    _require(
        power_design.get("candidate_diversity_noninferiority_margin_sd")
        == plan["candidate_diversity_noninferiority_margin_sd"],
        "power design diversity margin must match the provisional candidate threshold",
    )
    _require(
        power_design.get("diversity_noninferiority_formal_claim_requires_separate_power") is True,
        "diversity non-inferiority claim must require separate power",
    )
    _require(
        power_design.get("final_sample_size_status")
        == "not_calculated_requires_blinded_pilot_variance_and_prospective_simulation",
        "final sample size must remain unresolved pending prospective simulation",
    )
    _require(
        plan["primary_population_guardrail"] == "between_participant_idea_diversity_noninferiority",
        "primary population guardrail cannot be changed in this template",
    )
    _require(plan["timepoints"] == EXPECTED_TIMEPOINTS, "timepoints do not match the frozen draft sequence")

    sesoi = plan["candidate_smallest_effect_size_of_interest_sd"]
    margin = plan["candidate_diversity_noninferiority_margin_sd"]
    _require(type(sesoi) in (int, float) and 0 < sesoi <= 1, "candidate SESOI must be in (0, 1]")
    _require(type(margin) in (int, float) and 0 < margin <= 1, "candidate diversity margin must be in (0, 1]")
    _require(
        plan["candidate_thresholds_status"] == "provisional_review_required_before_preregistration",
        "candidate thresholds must remain explicitly provisional",
    )

    sessions = plan["intervention_duration_sessions"]
    _require(isinstance(sessions, dict), "intervention_duration_sessions must be an object")
    _require(
        type(sessions.get("minimum")) is int and type(sessions.get("maximum")) is int,
        "session bounds must be integers",
    )
    _require(1 <= sessions["minimum"] <= sessions["maximum"] <= 100, "invalid intervention session bounds")

    delayed = plan["delayed_transfer_window_days"]
    _require(isinstance(delayed, dict), "delayed_transfer_window_days must be an object")
    _require(
        type(delayed.get("minimum")) is int and type(delayed.get("maximum")) is int,
        "delayed-transfer bounds must be integers",
    )
    _require(1 <= delayed["minimum"] <= delayed["maximum"] <= 365, "invalid delayed-transfer window")

    pilot = plan["pilot"]
    _require(isinstance(pilot, dict), "pilot must be an object")
    _require(pilot.get("efficacy_claim_permitted") is False, "pilot must not authorize efficacy claims")
    bounds = pilot.get("provisional_participant_range")
    _require(isinstance(bounds, list) and len(bounds) == 2, "pilot participant range must contain [min, max]")
    _require(
        all(type(x) is int for x in bounds) and 1 <= bounds[0] <= bounds[1] <= 500,
        "invalid provisional pilot participant range",
    )
    _require(
        pilot.get("confirmatory_cohort_must_be_fresh_after_outcome_informed_redesign") is True,
        "confirmatory cohort must be fresh after outcome-informed redesign",
    )

    randomization = plan["randomization"]
    _require(isinstance(randomization, dict), "randomization must be an object")
    _require(randomization.get("design") == "parallel_arms", "primary design must remain parallel arms")
    _require(
        randomization.get("stratify_by_prior_domain_experience") is True,
        "stratification by prior domain experience must remain enabled",
    )

    resources = plan["resource_matching"]
    _require(isinstance(resources, dict), "resource_matching must be an object")
    _require(all(value is False for value in resources.values()), "resource/model/tool identities must remain unfrozen in the draft template")

    prohibited = plan["prohibited_reuse"]
    _require(isinstance(prohibited, list), "prohibited_reuse must be an array")
    _require(REQUIRED_PROHIBITED_REUSE.issubset(set(prohibited)), "VART/ART-EYE separation rules are incomplete")

    governance = plan["data_governance"]
    _require(isinstance(governance, dict), "data_governance must be an object")
    _require(governance.get("default_private") is True, "data must remain private by default")
    _require(governance.get("publication_opt_in") is True, "publication must require opt-in")
    _require(governance.get("training_use_separate_opt_in") is True, "training use must require separate opt-in")
    _require(governance.get("psychological_profiling_permitted") is False, "psychological profiling is prohibited")
    _require(governance.get("minors_in_initial_cohort") is False, "initial cohort must remain adults-only")

    claim_ceiling = plan["claim_ceiling"]
    _require(
        isinstance(claim_ceiling, str) and "No human capability claim" in claim_ceiling,
        "claim ceiling must explicitly prohibit human capability claims before qualification",
    )
    _require(isinstance(plan["notes"], list) and len(plan["notes"]) >= 3, "notes must preserve research caveats")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan",
        type=Path,
        default=Path("docs/research/LCI_HUMAN_CREATIVE_TRANSFER_001_PLAN.template.json"),
        help="path to the HCT-001 plan JSON",
    )
    args = parser.parse_args(argv)
    try:
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        validate_plan(plan)
    except (OSError, json.JSONDecodeError, PlanValidationError) as exc:
        print(f"HCT001_PLAN_INVALID: {exc}", file=sys.stderr)
        return 2
    print("HCT001_PLAN_VALID_NON_AUTHORIZING")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
