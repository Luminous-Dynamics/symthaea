"""Adversarial tests for the HCT-001 non-authorizing plan validator."""
from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

# Support both:
#   python -m unittest discover -s scripts -p 'test_validate_lci_hct001_plan.py'
# and package-style discovery from the repository root.
try:
    from .validate_lci_hct001_plan import PlanValidationError, validate_plan
except ImportError:
    from validate_lci_hct001_plan import PlanValidationError, validate_plan

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
PLAN_PATH = (
    REPOSITORY_ROOT
    / "docs"
    / "research"
    / "LCI_HUMAN_CREATIVE_TRANSFER_001_PLAN.template.json"
)


class Hct001PlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not PLAN_PATH.is_file():
            raise FileNotFoundError(f"HCT-001 template not found: {PLAN_PATH}")
        cls.valid = json.loads(PLAN_PATH.read_text(encoding="utf-8"))

    def rejected(self, mutate, expected_fragment: str):
        plan = copy.deepcopy(self.valid)
        mutate(plan)
        with self.assertRaisesRegex(PlanValidationError, expected_fragment):
            validate_plan(plan)

    def test_valid_template_passes_without_authorization(self):
        validate_plan(self.valid)
        self.assertFalse(self.valid["execution_authorized"])
        self.assertFalse(self.valid["confirmatory_execution_authorized"])
        self.assertFalse(self.valid["claim_authorized"])

    def test_execution_authorization_is_rejected(self):
        self.rejected(lambda p: p.update(execution_authorized=True), "execution_authorized")

    def test_confirmatory_authorization_is_rejected(self):
        self.rejected(lambda p: p.update(confirmatory_execution_authorized=True), "confirmatory_execution_authorized")

    def test_claim_authorization_is_rejected(self):
        self.rejected(lambda p: p.update(claim_authorized=True), "claim_authorized")

    def test_duplicate_or_missing_condition_is_rejected(self):
        self.rejected(lambda p: p.update(conditions=["HUMAN_ONLY", "OPEN_AI", "OPEN_AI", "LCI"]), "conditions")

    def test_primary_outcome_cannot_be_replaced(self):
        self.rejected(lambda p: p.update(primary_efficacy_outcome="assisted_artifact_quality"), "primary efficacy")

    def test_primary_contrast_cannot_be_replaced(self):
        self.rejected(lambda p: p.update(primary_contrast="LCI_vs_OPEN_AI"), "primary contrast")

    def test_diversity_noninferiority_requires_separate_power(self):
        self.rejected(
            lambda p: p["power_design"].update(diversity_noninferiority_formal_claim_requires_separate_power=False),
            "separate power",
        )

    def test_final_sample_size_must_remain_unresolved(self):
        self.rejected(
            lambda p: p["power_design"].update(final_sample_size_status="confirmed"),
            "final sample size must remain unresolved",
        )

    def test_pilot_cannot_authorize_efficacy_claim(self):
        self.rejected(lambda p: p["pilot"].update(efficacy_claim_permitted=True), "pilot must not authorize")

    def test_confirmatory_cohort_must_be_fresh(self):
        self.rejected(
            lambda p: p["pilot"].update(confirmatory_cohort_must_be_fresh_after_outcome_informed_redesign=False),
            "fresh",
        )

    def test_vart_confirmatory_data_reuse_is_rejected(self):
        self.rejected(lambda p: p.update(prohibited_reuse=[]), "separation rules")

    def test_default_private_cannot_be_disabled(self):
        self.rejected(lambda p: p["data_governance"].update(default_private=False), "private by default")

    def test_psychological_profiling_is_rejected(self):
        self.rejected(
            lambda p: p["data_governance"].update(psychological_profiling_permitted=True),
            "profiling is prohibited",
        )

    def test_publication_requires_opt_in(self):
        self.rejected(lambda p: p["data_governance"].update(publication_opt_in=False), "publication must require opt-in")

    def test_training_requires_separate_opt_in(self):
        self.rejected(
            lambda p: p["data_governance"].update(training_use_separate_opt_in=False),
            "training use must require separate opt-in",
        )

    def test_provisional_threshold_status_cannot_be_removed(self):
        self.rejected(lambda p: p.update(candidate_thresholds_status="frozen"), "provisional")

    def test_invalid_sample_bounds_are_rejected(self):
        self.rejected(lambda p: p["pilot"].update(provisional_participant_range=[50, 20]), "participant range")

    def test_resource_matching_must_not_be_claimed_frozen(self):
        self.rejected(
            lambda p: p["resource_matching"].update(model_and_version_frozen=True),
            "must remain unfrozen",
        )

    def test_ethics_approval_cannot_be_invented(self):
        self.rejected(
            lambda p: p["independent_ethics_review"].update(status="approved", approval_reference="fictional"),
            "not be represented as complete",
        )

    def test_wrong_repository_identity_is_rejected(self):
        self.rejected(
            lambda p: p["repository_sources"]["symtropy"].update(repository="other/project"),
            "repository mismatch",
        )

    def test_wrong_timepoint_order_is_rejected(self):
        self.rejected(lambda p: p.update(timepoints=list(reversed(p["timepoints"]))), "timepoints")


if __name__ == "__main__":
    unittest.main()
