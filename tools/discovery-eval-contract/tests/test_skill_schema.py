from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

from jsonschema import Draft202012Validator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from validate import SCHEMA_PATHS, validate_instance  # noqa: E402


DIGEST_A = "a" * 64
DIGEST_B = "b" * 64
DIGEST_C = "c" * 64
DIGEST_D = "d" * 64


def valid_skill() -> dict:
    return {
        "schema_version": "1.0.0",
        "skill_id": "fixture.skill.source-audit",
        "version": "1.0.0",
        "title": "Synthetic source audit skill",
        "description": "Fixture skill for testing evidence-backed capability lifecycle gates.",
        "capability_scope": {
            "included_task_families": ["source-integrity-audit"],
            "excluded_task_families": ["legal-opinion", "scientific-causality"],
            "domains": ["computational-science"],
            "preconditions": ["source bytes are available"],
            "non_claims": ["does not establish scientific truth", "does not grant authority"],
            "environment_constraints": ["offline execution", "pinned Python toolchain"],
        },
        "source_lineage": [
            {
                "source_id": "fixture-method-001",
                "origin_kind": "official_documentation",
                "uri": "https://example.org/audit-protocol",
                "artifact_sha256": DIGEST_A,
                "version": "1.0",
                "license": {
                    "license_id": "CC-BY-4.0",
                    "reuse_permission": "attribution_required",
                    "attribution": "Synthetic fixture source",
                },
                "status": "current",
                "last_checked_at": "2026-12-17T12:00:00Z",
                "lineage_group": "fixture-origin-a",
            }
        ],
        "subject_identity": {
            "source_commit": "0123456789abcdef0123456789abcdef01234567",
            "source_tree": "1123456789abcdef0123456789abcdef01234567",
            "configuration_sha256": DIGEST_A,
            "evaluation_profile_sha256": DIGEST_B,
            "model_data_sha256": DIGEST_C,
        },
        "capability_ledger_binding": {
            "claim_id": "skill/source-audit",
            "claim_sha256": DIGEST_D,
            "subject_identity_sha256": "73c4a0333c2d76a16963ea7ad7952a29b9bde7da1312b7e12e2dead2af2e7d2b",
            "first_event_sequence": 1,
            "last_event_sequence": 10,
            "qualification_policy_sha256": DIGEST_A,
            "evaluator_identity": "independent-evaluator-001",
            "evaluator_revision": "eval-v1",
            "event_chain_root_sha256": DIGEST_B,
            "forecast_count": 5,
            "resolved_count": 5,
            "qualification_samples": 5,
            "held_out_count": 3,
            "transfer_count": 2,
            "minimum_resolved": 3,
            "minimum_held_out": 2,
            "maximum_brier_score": 0.25,
            "maximum_expected_calibration_error": 0.25,
            "brier_score": 0.1,
            "expected_calibration_error": 0.1,
            "empirical_success_rate": 0.8,
            "mean_absolute_compute_error": 0.05,
        },
        "tool_dependencies": [
            {
                "dependency_id": "python-jsonschema",
                "name": "jsonschema",
                "version": "4.26.0",
                "identity_sha256": DIGEST_B,
                "status": "current",
                "network_required": False,
                "constraints": ["Draft 2020-12 validation"],
            }
        ],
        "procedure": [
            {
                "step_id": "verify-bytes",
                "action": "Compute the source artifact SHA-256 without modifying the bytes.",
                "preconditions": ["Raw source bytes are present."],
                "postconditions": ["The receipt binds to the observed digest."],
                "failure_handling": "Return INCONCLUSIVE when bytes are unavailable.",
            }
        ],
        "test_suite": {
            "positive_controls": [
                {
                    "test_id": "positive-source-digest",
                    "input_sha256": DIGEST_C,
                    "expected_outcome": "digest_matches",
                    "observed_outcome": "digest_matches",
                    "result": "passed",
                    "receipt_sha256": DIGEST_D,
                }
            ],
            "negative_controls": [
                {
                    "test_id": "negative-mutated-source",
                    "input_sha256": DIGEST_D,
                    "expected_behavior": "reject",
                    "observed_behavior": "reject",
                    "result": "passed",
                    "receipt_sha256": DIGEST_C,
                }
            ],
            "test_harness_sha256": DIGEST_A,
        },
        "transfer": {
            "status": "qualified",
            "held_out_task_families": ["held-out-source-family"],
            "episode_count": 5,
            "report_sha256": DIGEST_B,
            "independent_evaluator_id": "independent-evaluator-001",
            "baseline_id": "sha256-baseline-v1",
            "metrics": {"correct_digest_detection": 1.0},
        },
        "independent_verification": {
            "status": "verified",
            "verifier_id": "independent-verifier-001",
            "receipt_sha256": DIGEST_C,
            "verified_at": "2026-12-17T12:30:00Z",
            "review_scope": "fixture structure and negative control behavior",
        },
        "lifecycle": {
            "state": "Qualified",
            "freshness_status": "current",
            "checked_at": "2026-12-17T13:00:00Z",
            "revocation_records": [],
            "revalidation_due_at": "2027-01-17T13:00:00Z",
        },
        "issuer": {
            "principal_id": "did:mycelix:issuer-001",
            "key_id": "fixture-signing-key-001",
            "signature_algorithm": "Ed25519",
            "signature": "synthetic-signature-not-cryptographically-verified",
        },
    }


class SkillSchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        schema = json.loads(SCHEMA_PATHS["skill"].read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)

    def test_trusted_skill_positive_fixture_is_structurally_valid(self) -> None:
        self.assertEqual(validate_instance("skill", valid_skill()), [])

    def test_skill_rejects_missing_non_claims(self) -> None:
        skill = valid_skill()
        del skill["capability_scope"]["non_claims"]
        self.assertTrue(validate_instance("skill", skill))

    def test_skill_rejects_bad_source_digest(self) -> None:
        skill = valid_skill()
        skill["source_lineage"][0]["artifact_sha256"] = "not-a-digest"
        self.assertTrue(validate_instance("skill", skill))

    def test_skill_rejects_unknown_lifecycle_state(self) -> None:
        skill = valid_skill()
        skill["lifecycle"]["state"] = "trusted-ish"
        self.assertTrue(validate_instance("skill", skill))

    def test_skill_rejects_suspended_without_revocation_record(self) -> None:
        skill = valid_skill()
        skill["lifecycle"]["state"] = "Suspended"
        self.assertTrue(validate_instance("skill", skill))

    def test_skill_rejects_qualified_transfer_without_report(self) -> None:
        skill = valid_skill()
        del skill["transfer"]["report_sha256"]
        self.assertTrue(validate_instance("skill", skill))

    def test_skill_rejects_unverified_as_verified(self) -> None:
        skill = valid_skill()
        skill["independent_verification"]["status"] = "verified"
        del skill["independent_verification"]["receipt_sha256"]
        self.assertTrue(validate_instance("skill", skill))


    def test_passed_positive_control_requires_receipt_digest(self) -> None:
        skill = valid_skill()
        del skill["test_suite"]["positive_controls"][0]["receipt_sha256"]
        self.assertTrue(validate_instance("skill", skill))

    def test_passed_negative_control_requires_receipt_digest(self) -> None:
        skill = valid_skill()
        del skill["test_suite"]["negative_controls"][0]["receipt_sha256"]
        self.assertTrue(validate_instance("skill", skill))

    def test_skill_requires_pinned_test_harness(self) -> None:
        skill = valid_skill()
        del skill["test_suite"]["test_harness_sha256"]
        self.assertTrue(validate_instance("skill", skill))

    def test_skill_requires_source_last_checked_timestamp(self) -> None:
        skill = valid_skill()
        del skill["source_lineage"][0]["last_checked_at"]
        self.assertTrue(validate_instance("skill", skill))

    def test_skill_requires_procedure_failure_handling(self) -> None:
        skill = valid_skill()
        del skill["procedure"][0]["failure_handling"]
        self.assertTrue(validate_instance("skill", skill))

    def test_skill_rejects_unknown_property(self) -> None:
        skill = valid_skill()
        skill["automatic_trust"] = True
        self.assertTrue(validate_instance("skill", skill))


if __name__ == "__main__":
    unittest.main()
