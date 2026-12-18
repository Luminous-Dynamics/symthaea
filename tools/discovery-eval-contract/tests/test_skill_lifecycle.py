from __future__ import annotations

import json
import subprocess
import tempfile
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from skill_lifecycle import validate_skill_lifecycle  # noqa: E402
from test_skill_schema import valid_skill  # noqa: E402


class SkillLifecycleTests(unittest.TestCase):
    def test_qualified_skill_with_current_sources_passes(self) -> None:
        self.assertEqual(validate_skill_lifecycle(valid_skill()), [])

    def test_qualified_skill_requires_independent_verifier(self) -> None:
        skill = valid_skill()
        skill["independent_verification"]["verifier_id"] = skill["issuer"]["principal_id"]
        self.assertIn(
            "qualified skill verifier_id must differ from issuer.principal_id",
            validate_skill_lifecycle(skill),
        )

    def test_qualified_skill_rejects_unknown_license(self) -> None:
        skill = valid_skill()
        skill["source_lineage"][0]["license"]["reuse_permission"] = "unknown"
        self.assertTrue(validate_skill_lifecycle(skill))

    def test_qualified_skill_rejects_retracted_source(self) -> None:
        skill = valid_skill()
        skill["source_lineage"][0]["status"] = "retracted"
        self.assertTrue(validate_skill_lifecycle(skill))

    def test_qualified_skill_rejects_changed_dependency(self) -> None:
        skill = valid_skill()
        skill["tool_dependencies"][0]["status"] = "changed"
        self.assertTrue(validate_skill_lifecycle(skill))

    def test_qualified_skill_requires_positive_and_negative_controls(self) -> None:
        skill = valid_skill()
        skill["test_suite"]["negative_controls"][0]["result"] = "not_run"
        self.assertTrue(validate_skill_lifecycle(skill))

    def test_passed_positive_control_must_match_expected_outcome(self) -> None:
        skill = valid_skill()
        skill["test_suite"]["positive_controls"][0]["observed_outcome"] = "wrong"
        self.assertTrue(validate_skill_lifecycle(skill))

    def test_passed_negative_control_must_match_expected_behavior(self) -> None:
        skill = valid_skill()
        skill["test_suite"]["negative_controls"][0]["observed_behavior"] = "accept"
        self.assertTrue(validate_skill_lifecycle(skill))

    def test_qualified_skill_requires_held_out_transfer(self) -> None:
        skill = valid_skill()
        skill["transfer"]["status"] = "inconclusive"
        self.assertTrue(validate_skill_lifecycle(skill))

    def test_stale_skill_requires_stale_source_or_dependency_marker(self) -> None:
        skill = valid_skill()
        skill["lifecycle"]["freshness_status"] = "stale"
        self.assertTrue(validate_skill_lifecycle(skill))

    def test_suspended_skill_requires_revocation_record(self) -> None:
        skill = valid_skill()
        skill["lifecycle"]["state"] = "Suspended"
        self.assertTrue(validate_skill_lifecycle(skill))

    def test_duplicate_source_ids_fail(self) -> None:
        skill = valid_skill()
        skill["source_lineage"].append(dict(skill["source_lineage"][0]))
        self.assertTrue(validate_skill_lifecycle(skill))


    def test_skill_cli_accepts_qualified_fixture(self) -> None:
        skill = valid_skill()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "skill.json"
            path.write_text(json.dumps(skill), encoding="utf-8")
            result = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve().parents[1] / "validate_skill.py"),
                    "--skill-artifact",
                    str(path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PASS", result.stdout)

    def test_skill_cli_rejects_qualified_artifact_with_retracted_source(self) -> None:
        skill = valid_skill()
        skill["source_lineage"][0]["status"] = "retracted"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "skill.json"
            path.write_text(json.dumps(skill), encoding="utf-8")
            result = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve().parents[1] / "validate_skill.py"),
                    "--skill-artifact",
                    str(path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("qualified skill contains", result.stdout)

    def test_revoked_verification_requires_suspended_or_retired_state(self) -> None:
        skill = valid_skill()
        skill["independent_verification"]["status"] = "revoked"
        self.assertTrue(validate_skill_lifecycle(skill))

    def test_qualified_skill_rejects_non_monotonic_ledger_sequence(self) -> None:
        skill = valid_skill()
        skill["capability_ledger_binding"]["last_event_sequence"] = 0
        self.assertTrue(validate_skill_lifecycle(skill))

    def test_qualified_skill_rejects_ledger_event_count_mismatch(self) -> None:
        skill = valid_skill()
        skill["capability_ledger_binding"]["resolved_count"] = 6
        self.assertTrue(validate_skill_lifecycle(skill))

    def test_qualified_skill_rejects_non_current_freshness(self) -> None:
        skill = valid_skill()
        skill["lifecycle"]["freshness_status"] = "stale"
        self.assertTrue(validate_skill_lifecycle(skill))




    def test_canonical_subject_digest_is_independent_of_mapping_order(self) -> None:
        skill = valid_skill()
        skill["subject_identity"] = dict(reversed(list(skill["subject_identity"].items())))
        self.assertEqual(validate_skill_lifecycle(skill), [])

    def test_qualified_skill_rejects_mismatched_ledger_subject_digest(self) -> None:
        skill = valid_skill()
        skill["capability_ledger_binding"]["subject_identity_sha256"] = "f" * 64
        self.assertIn(
            "capability ledger subject_identity_sha256 does not match the canonical subject identity",
            validate_skill_lifecycle(skill),
        )

    def test_qualified_skill_rejects_brier_above_ledger_policy(self) -> None:
        skill = valid_skill()
        skill["capability_ledger_binding"]["brier_score"] = 0.3
        self.assertIn(
            "qualified skill exceeds capability ledger maximum_brier_score",
            validate_skill_lifecycle(skill),
        )

    def test_qualified_skill_rejects_ece_above_ledger_policy(self) -> None:
        skill = valid_skill()
        skill["capability_ledger_binding"]["expected_calibration_error"] = 0.3
        self.assertIn(
            "qualified skill exceeds capability ledger maximum_expected_calibration_error",
            validate_skill_lifecycle(skill),
        )

    def test_qualified_skill_rejects_insufficient_held_out_samples(self) -> None:
        skill = valid_skill()
        skill["capability_ledger_binding"]["held_out_count"] = 1
        skill["capability_ledger_binding"]["qualification_samples"] = 3
        skill["capability_ledger_binding"]["transfer_count"] = 2
        self.assertIn(
            "qualified skill does not meet capability ledger minimum_held_out",
            validate_skill_lifecycle(skill),
        )

    def test_qualified_skill_rejects_qualification_sample_count_mismatch(self) -> None:
        skill = valid_skill()
        skill["capability_ledger_binding"]["qualification_samples"] = 4
        self.assertIn(
            "capability ledger qualification_samples must equal held_out_count plus transfer_count",
            validate_skill_lifecycle(skill),
        )


    def test_qualified_skill_rejects_transfer_evaluator_collision(self) -> None:
        skill = valid_skill()
        skill["transfer"]["independent_evaluator_id"] = skill["issuer"]["principal_id"]
        self.assertIn(
            "qualified skill transfer evaluator must be present and distinct from issuer",
            validate_skill_lifecycle(skill),
        )

    def test_qualified_skill_requires_pinned_test_harness(self) -> None:
        skill = valid_skill()
        skill["test_suite"]["test_harness_sha256"] = None
        self.assertIn(
            "qualified skill requires a pinned test_harness_sha256",
            validate_skill_lifecycle(skill),
        )

    def test_qualified_skill_requires_failure_handling(self) -> None:
        skill = valid_skill()
        skill["procedure"][0]["failure_handling"] = ""
        self.assertIn(
            "qualified skill requires failure_handling on every procedure step",
            validate_skill_lifecycle(skill),
        )

    def test_qualified_skill_requires_source_review_timestamp(self) -> None:
        skill = valid_skill()
        del skill["source_lineage"][0]["last_checked_at"]
        self.assertIn(
            "qualified skill requires last_checked_at for every source",
            validate_skill_lifecycle(skill),
        )

    def test_qualified_skill_rejects_no_held_out_ledger_evidence(self) -> None:
        skill = valid_skill()
        skill["capability_ledger_binding"]["held_out_count"] = 0
        self.assertTrue(validate_skill_lifecycle(skill))


if __name__ == "__main__":
    unittest.main()
