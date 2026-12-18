from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from copy import deepcopy
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cross_validate import validate_pair  # noqa: E402
from test_schema_contracts import DIGEST_B, valid_episode, valid_receipt  # noqa: E402


def bound_pair() -> tuple[dict, dict, bytes]:
    episode = valid_episode()
    episode_bytes = json.dumps(episode, sort_keys=True, separators=(",", ":")).encode()
    receipt = valid_receipt()
    receipt["episode_manifest_sha256"] = hashlib.sha256(episode_bytes).hexdigest()
    receipt["artifacts"].append(
        {
            "artifact_id": "replay-001",
            "role": "replay",
            "sha256": DIGEST_B,
            "byte_length": 128,
            "media_type": "application/octet-stream",
        }
    )
    return episode, receipt, episode_bytes


class DiscoveryPairInvariantTests(unittest.TestCase):
    def test_exact_bound_pair_passes(self) -> None:
        episode, receipt, episode_bytes = bound_pair()
        self.assertEqual(
            validate_pair(episode, receipt, episode_bytes, expected_head=receipt["exact_head"]),
            [],
        )

    def test_manifest_byte_digest_mismatch_fails(self) -> None:
        episode, receipt, episode_bytes = bound_pair()
        self.assertTrue(validate_pair(episode, receipt, episode_bytes + b" ", None))

    def test_expected_head_mismatch_fails(self) -> None:
        episode, receipt, episode_bytes = bound_pair()
        self.assertIn(
            "receipt.exact_head does not match --expected-head",
            validate_pair(episode, receipt, episode_bytes, expected_head="f" * 40),
        )

    def test_repeat_index_cannot_exceed_declared_trials(self) -> None:
        episode, receipt, episode_bytes = bound_pair()
        receipt["trial"]["repeat_index"] = 6
        self.assertTrue(validate_pair(episode, receipt, episode_bytes))

    def test_environment_must_match_episode_contract(self) -> None:
        episode, receipt, episode_bytes = bound_pair()
        receipt["environment"]["architecture"] = "aarch64"
        self.assertTrue(validate_pair(episode, receipt, episode_bytes))

    def test_gate_cannot_reference_unknown_artifact(self) -> None:
        episode, receipt, episode_bytes = bound_pair()
        receipt["gate_results"][0]["evidence_artifact_ids"] = ["missing"]
        self.assertTrue(validate_pair(episode, receipt, episode_bytes))

    def test_claim_support_requires_known_evidence(self) -> None:
        episode, receipt, episode_bytes = bound_pair()
        receipt["claim_relations"][0]["evidence_artifact_ids"] = []
        self.assertTrue(validate_pair(episode, receipt, episode_bytes))

    def test_duplicate_artifact_identifiers_fail(self) -> None:
        episode, receipt, episode_bytes = bound_pair()
        receipt["artifacts"].append(deepcopy(receipt["artifacts"][0]))
        self.assertTrue(validate_pair(episode, receipt, episode_bytes))

    def test_pass_requires_completed_execution_and_all_gates_pass(self) -> None:
        episode, receipt, episode_bytes = bound_pair()
        receipt["gate_results"][0]["outcome"] = "FAIL"
        self.assertTrue(validate_pair(episode, receipt, episode_bytes))

    def test_replay_claim_must_bind_a_replay_artifact(self) -> None:
        episode, receipt, episode_bytes = bound_pair()
        receipt["artifacts"] = [
            item for item in receipt["artifacts"] if item["role"] != "replay"
        ]
        self.assertTrue(validate_pair(episode, receipt, episode_bytes))

    def test_adjudication_rubric_must_match_episode_commitment(self) -> None:
        episode, receipt, episode_bytes = bound_pair()
        receipt["scientific_adjudication"]["rubric_sha256"] = "e" * 64
        self.assertTrue(validate_pair(episode, receipt, episode_bytes))

    def test_not_run_must_not_be_reported_as_pass(self) -> None:
        episode, receipt, episode_bytes = bound_pair()
        receipt["execution"] = {"status": "not_run"}
        receipt["terminal_disposition"] = "PASS"
        self.assertTrue(validate_pair(episode, receipt, episode_bytes))


    def test_resource_budget_overrun_is_rejected(self) -> None:
        episode, receipt, episode_bytes = bound_pair()
        receipt["cost_ledger"]["wall_seconds"]["value"] = 601
        self.assertIn(
            "receipt.cost_ledger.wall_seconds exceeds the declared episode budget",
            validate_pair(episode, receipt, episode_bytes),
        )

    def test_resource_budget_unit_mismatch_is_rejected(self) -> None:
        episode, receipt, episode_bytes = bound_pair()
        receipt["cost_ledger"]["tool_calls"]["unit"] = "seconds"
        self.assertIn(
            "receipt.cost_ledger.tool_calls.unit must be 'calls'",
            validate_pair(episode, receipt, episode_bytes),
        )


    def test_pass_requires_independent_replay_or_explicit_ineligibility(self) -> None:
        episode, receipt, episode_bytes = bound_pair()
        receipt["independent_replay"]["status"] = "pending"
        self.assertIn(
            "PASS requires independent replay to be passed or explicitly not_eligible",
            validate_pair(episode, receipt, episode_bytes),
        )

    def test_pass_requires_accepted_or_not_applicable_adjudication(self) -> None:
        episode, receipt, episode_bytes = bound_pair()
        receipt["scientific_adjudication"]["status"] = "inconclusive"
        self.assertIn(
            "PASS requires scientific adjudication accepted or explicitly not_applicable",
            validate_pair(episode, receipt, episode_bytes),
        )


    def test_experiment_budget_is_enforced_separately_from_tool_calls(self) -> None:
        episode, receipt, episode_bytes = bound_pair()
        receipt["cost_ledger"]["experiments"]["value"] = 3
        receipt["cost_ledger"]["tool_calls"]["value"] = 1
        self.assertIn(
            "receipt.cost_ledger.experiments exceeds the declared episode budget",
            validate_pair(episode, receipt, episode_bytes),
        )

    def test_timeout_requires_timeout_disposition(self) -> None:
        episode, receipt, episode_bytes = bound_pair()
        receipt["execution"]["status"] = "timeout"
        receipt["terminal_disposition"] = "FAIL"
        self.assertTrue(validate_pair(episode, receipt, episode_bytes))

    def test_pair_cli_accepts_a_bound_valid_pair(self) -> None:
        episode, receipt, episode_bytes = bound_pair()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            episode_path = root / "episode.json"
            receipt_path = root / "receipt.json"
            episode_path.write_bytes(episode_bytes)
            receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
            result = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve().parents[1] / "validate_pair.py"),
                    "--episode-manifest",
                    str(episode_path),
                    "--run-receipt",
                    str(receipt_path),
                    "--expected-head",
                    receipt["exact_head"],
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PASS", result.stdout)

    def test_pair_cli_rejects_a_manifest_byte_change(self) -> None:
        episode, receipt, episode_bytes = bound_pair()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            episode_path = root / "episode.json"
            receipt_path = root / "receipt.json"
            episode_path.write_bytes(episode_bytes + b" ")
            receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
            result = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve().parents[1] / "validate_pair.py"),
                    "--episode-manifest",
                    str(episode_path),
                    "--run-receipt",
                    str(receipt_path),
                    "--expected-head",
                    receipt["exact_head"],
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("does not match the exact episode manifest bytes", result.stdout)


if __name__ == "__main__":
    unittest.main()
