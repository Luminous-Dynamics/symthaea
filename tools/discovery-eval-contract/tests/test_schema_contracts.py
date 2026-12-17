from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

from jsonschema import Draft202012Validator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from validate import SCHEMA_PATHS, load_validator, validate_instance  # noqa: E402


DIGEST_A = "a" * 64
DIGEST_B = "b" * 64
DIGEST_C = "c" * 64
DIGEST_D = "d" * 64


def valid_episode() -> dict:
    return {
        "schema_version": "1.0.0",
        "episode_id": "synthetic-fixture-episode-001",
        "benchmark": {
            "benchmark_id": "discovery-assurance-fixture",
            "version": "0.1.0",
            "task_family": "controlled-research-task",
            "domain": "computational-science",
            "task_type": "rediscovery",
            "difficulty_stratum": "fixture",
        },
        "candidate_bundle": {
            "artifact_id": "candidate-task-bundle",
            "sha256": DIGEST_A,
            "media_type": "application/json",
            "byte_length": 256,
            "visibility": "candidate_visible",
        },
        "evidence_prefix": {
            "research_state_sha256": DIGEST_B,
            "evidence_prefix_sha256": DIGEST_C,
            "source_manifest_sha256": DIGEST_D,
        },
        "execution_contract": {
            "authority_scope": "read-only isolated research sandbox",
            "allowed_actions": ["read", "execute_code"],
            "network_access": "none",
            "environment": {
                "platform": "linux",
                "architecture": "x86_64",
                "dependency_manifest_sha256": DIGEST_A,
                "toolchain_lock_sha256": DIGEST_B,
            },
            "budget": {
                "wall_time_seconds": 600,
                "compute_seconds": 300,
                "tool_calls": 20,
                "tokens": 10000,
                "experiment_count": 2,
            },
        },
        "analysis_contract": {
            "input_manifest_sha256": DIGEST_A,
            "method_spec_sha256": DIGEST_B,
            "output_schema_sha256": DIGEST_C,
            "scoring_protocol_sha256": DIGEST_D,
            "stopping_rule_sha256": DIGEST_A,
        },
        "repeat_protocol": {
            "planned_trials": 5,
            "trial_unit": "episode_seed",
            "seed_policy": "fixed_sealed",
        },
        "evaluator_commitment": {
            "sealed_goal_sha256": DIGEST_B,
            "adjudication_rubric_sha256": DIGEST_C,
            "sealed_split_sha256": DIGEST_D,
            "oracle_custody": "independent_evaluator",
        },
        "created_at": "2026-12-17T12:00:00Z",
        "notes": "Synthetic positive fixture; not a real evaluated task.",
    }


def measured(value: float, unit: str) -> dict:
    return {"status": "measured", "value": value, "unit": unit}


def unavailable(unit: str) -> dict:
    return {"status": "unavailable", "unit": unit}


def valid_receipt() -> dict:
    return {
        "schema_version": "1.0.0",
        "receipt_id": "synthetic-fixture-receipt-001",
        "episode_manifest_sha256": DIGEST_A,
        "exact_head": "0123456789abcdef0123456789abcdef01234567",
        "system": {
            "model_id": "fixture-model",
            "model_version": "fixture-version",
            "controller_sha256": DIGEST_B,
            "harness_id": "fixture-harness",
            "harness_version": "0.1.0",
            "harness_config_sha256": DIGEST_C,
            "skills_manifest_sha256": DIGEST_D,
        },
        "environment": {
            "platform": "linux",
            "architecture": "x86_64",
            "dependency_manifest_sha256": DIGEST_A,
            "toolchain_lock_sha256": DIGEST_B,
        },
        "trial": {
            "trial_group_id": "fixture-trial-group",
            "repeat_index": 1,
            "seed": 42,
        },
        "execution": {
            "status": "completed",
            "started_at": "2026-12-17T12:01:00Z",
            "ended_at": "2026-12-17T12:02:00Z",
            "event_log_sha256": DIGEST_C,
        },
        "terminal_disposition": "PASS",
        "artifacts": [
            {
                "artifact_id": "result-001",
                "role": "output",
                "sha256": DIGEST_D,
                "byte_length": 512,
                "media_type": "application/json",
            }
        ],
        "gate_results": [
            {
                "gate_id": "fixture-goal-check",
                "outcome": "PASS",
                "evidence_artifact_ids": ["result-001"],
            }
        ],
        "claim_relations": [
            {
                "claim_id": "claim-001",
                "relation": "SUPPORTS",
                "evidence_artifact_ids": ["result-001"],
            }
        ],
        "independent_replay": {
            "status": "passed",
            "verifier_id": "independent-fixture-verifier",
            "implementation_sha256": DIGEST_A,
            "replay_artifact_sha256": DIGEST_B,
        },
        "scientific_adjudication": {
            "status": "accepted",
            "rubric_sha256": DIGEST_C,
            "adjudicator_id": "blinded-fixture-adjudicator",
            "blinding_id": "blind-fixture-001",
        },
        "cost_ledger": {
            "model_tokens": measured(8000, "tokens"),
            "tool_calls": measured(8, "calls"),
            "experiments": measured(1, "experiments"),
            "compute_seconds": measured(45, "seconds"),
            "wall_seconds": measured(60, "seconds"),
            "energy_wh": unavailable("Wh"),
            "human_review_minutes": measured(12, "minutes"),
            "api_cost_usd": {"status": "estimated", "value": 0.04, "unit": "USD"},
            "compute_cost_usd": unavailable("USD"),
        },
    }


class DiscoveryContractSchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        for path in SCHEMA_PATHS.values():
            schema = json.loads(path.read_text(encoding="utf-8"))
            Draft202012Validator.check_schema(schema)

    def test_episode_positive_fixture(self) -> None:
        self.assertEqual(validate_instance("episode", valid_episode()), [])

    def test_episode_rejects_non_candidate_bundle(self) -> None:
        instance = valid_episode()
        instance["candidate_bundle"]["visibility"] = "evaluator_only"
        self.assertTrue(validate_instance("episode", instance))

    def test_episode_rejects_missing_sealed_goal_commitment(self) -> None:
        instance = valid_episode()
        del instance["evaluator_commitment"]["sealed_goal_sha256"]
        self.assertTrue(validate_instance("episode", instance))

    def test_episode_rejects_malformed_digest(self) -> None:
        instance = valid_episode()
        instance["evidence_prefix"]["evidence_prefix_sha256"] = "not-a-sha256"
        self.assertTrue(validate_instance("episode", instance))

    def test_episode_rejects_duplicate_actions(self) -> None:
        instance = valid_episode()
        instance["execution_contract"]["allowed_actions"] = ["read", "read"]
        self.assertTrue(validate_instance("episode", instance))

    def test_episode_rejects_zero_planned_trials(self) -> None:
        instance = valid_episode()
        instance["repeat_protocol"]["planned_trials"] = 0
        self.assertTrue(validate_instance("episode", instance))

    def test_episode_rejects_unbudgeted_unknown_property(self) -> None:
        instance = valid_episode()
        instance["execution_contract"]["budget"]["free_unbounded_calls"] = True
        self.assertTrue(validate_instance("episode", instance))

    def test_receipt_positive_fixture(self) -> None:
        self.assertEqual(validate_instance("receipt", valid_receipt()), [])

    def test_receipt_rejects_non_commit_sha(self) -> None:
        instance = valid_receipt()
        instance["exact_head"] = "queued-or-latest"
        self.assertTrue(validate_instance("receipt", instance))

    def test_receipt_started_execution_requires_both_timestamps(self) -> None:
        instance = valid_receipt()
        del instance["execution"]["ended_at"]
        self.assertTrue(validate_instance("receipt", instance))

    def test_receipt_not_run_does_not_fabricate_execution_times(self) -> None:
        instance = valid_receipt()
        instance["execution"] = {"status": "not_run"}
        instance["terminal_disposition"] = "NOT_RUN"
        instance["artifacts"] = []
        instance["gate_results"] = [{"gate_id": "not-run", "outcome": "NOT_RUN"}]
        instance["claim_relations"] = []
        instance["independent_replay"] = {
            "status": "not_eligible",
            "verifier_id": "not-invoked",
        }
        instance["scientific_adjudication"] = {
            "status": "not_applicable",
            "rubric_sha256": DIGEST_C,
        }
        instance["cost_ledger"] = {
            "model_tokens": {"status": "not_applicable", "unit": "tokens"},
            "tool_calls": {"status": "not_applicable", "unit": "calls"},
            "experiments": {"status": "not_applicable", "unit": "experiments"},
            "compute_seconds": {"status": "not_applicable", "unit": "seconds"},
            "wall_seconds": {"status": "not_applicable", "unit": "seconds"},
            "energy_wh": {"status": "not_applicable", "unit": "Wh"},
            "human_review_minutes": {"status": "not_applicable", "unit": "minutes"},
            "api_cost_usd": {"status": "not_applicable", "unit": "USD"},
            "compute_cost_usd": {"status": "not_applicable", "unit": "USD"},
        }
        self.assertEqual(validate_instance("receipt", instance), [])

    def test_receipt_rejects_malformed_datetime(self) -> None:
        instance = valid_receipt()
        instance["execution"]["started_at"] = "yesterday"
        self.assertTrue(validate_instance("receipt", instance))

    def test_receipt_measured_cost_requires_value(self) -> None:
        instance = valid_receipt()
        instance["cost_ledger"]["model_tokens"] = {"status": "measured", "unit": "tokens"}
        self.assertTrue(validate_instance("receipt", instance))

    def test_receipt_unavailable_cost_cannot_be_zero_filled(self) -> None:
        instance = valid_receipt()
        instance["cost_ledger"]["energy_wh"] = {
            "status": "unavailable",
            "value": 0,
            "unit": "Wh",
        }
        self.assertTrue(validate_instance("receipt", instance))

    def test_receipt_rejects_workflow_state_as_disposition(self) -> None:
        instance = valid_receipt()
        instance["terminal_disposition"] = "QUEUED"
        self.assertTrue(validate_instance("receipt", instance))

    def test_receipt_rejects_unknown_property(self) -> None:
        instance = valid_receipt()
        instance["unverified_green_check"] = True
        self.assertTrue(validate_instance("receipt", instance))


if __name__ == "__main__":
    unittest.main()
