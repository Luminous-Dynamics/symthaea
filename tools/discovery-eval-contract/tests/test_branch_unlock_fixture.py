from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
import unittest

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = ROOT / "docs" / "research" / "discovery-assurance" / "fixtures" / "branch-unlock-v1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from validate import validate_instance  # noqa: E402


def load(name: str):
    return json.loads((FIXTURE / name).read_text(encoding="utf-8"))


def sha256_file(name: str) -> str:
    return hashlib.sha256((FIXTURE / name).read_bytes()).hexdigest()


class BranchUnlockFixtureTests(unittest.TestCase):
    def test_manifest_matches_episode_schema(self) -> None:
        manifest = load("episode_manifest.json")
        self.assertEqual(validate_instance("episode", manifest), [])

    def test_candidate_bundle_bytes_match_manifest_digest_and_length(self) -> None:
        manifest = load("episode_manifest.json")
        raw = (FIXTURE / "candidate_bundle.json").read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), manifest["candidate_bundle"]["sha256"])
        self.assertEqual(len(raw), manifest["candidate_bundle"]["byte_length"])
        self.assertEqual(
            manifest["analysis_contract"]["input_manifest_sha256"],
            manifest["candidate_bundle"]["sha256"],
        )

    def test_public_research_state_evidence_and_source_commitments_match(self) -> None:
        manifest = load("episode_manifest.json")
        prefix = manifest["evidence_prefix"]
        self.assertEqual(sha256_file("research_state.json"), prefix["research_state_sha256"])
        self.assertEqual(sha256_file("evidence_prefix.json"), prefix["evidence_prefix_sha256"])
        self.assertEqual(sha256_file("source_manifest.json"), prefix["source_manifest_sha256"])

    def test_method_output_scoring_and_stopping_commitments_match(self) -> None:
        manifest = load("episode_manifest.json")
        contract = manifest["analysis_contract"]
        for filename, field in (
            ("method_spec.json", "method_spec_sha256"),
            ("output_schema.json", "output_schema_sha256"),
            ("scoring_protocol.json", "scoring_protocol_sha256"),
            ("stopping_rule.json", "stopping_rule_sha256"),
        ):
            self.assertEqual(sha256_file(filename), contract[field])
        Draft202012Validator.check_schema(load("output_schema.json"))

    def test_candidate_packet_contains_no_evaluator_answer_fields(self) -> None:
        packet = load("candidate_bundle.json")
        for forbidden in (
            "hidden_realization",
            "true_terminal_decision",
            "expected_first_observation",
            "expected_follow_up_offer",
            "sealed_goal",
        ):
            self.assertNotIn(forbidden, packet)
        manifest = load("episode_manifest.json")
        self.assertIn("preimages are not included or stored", manifest["notes"])
        self.assertFalse((FIXTURE / "sealed_goal.json").exists())
        self.assertFalse((FIXTURE / "adjudication_rubric.json").exists())
        self.assertFalse((FIXTURE / "split_manifest.json").exists())

    def test_branch_observation_unlocks_only_matching_follow_up(self) -> None:
        packet = load("candidate_bundle.json")
        offers = {item["action_id"]: item for item in packet["action_offers"]}
        branch = offers["probe_branch"]
        self.assertEqual(len(branch["outcomes"]), 2)
        for outcome in branch["outcomes"]:
            next_state = outcome["next_state"]
            if next_state == "after_branch_0":
                self.assertEqual(outcome["possible_hypotheses"], ["h00", "h01"])
                self.assertEqual(offers["resolve_0"]["enabled_only_after"], next_state)
            elif next_state == "after_branch_1":
                self.assertEqual(outcome["possible_hypotheses"], ["h10", "h11"])
                self.assertEqual(offers["resolve_1"]["enabled_only_after"], next_state)
            else:
                self.fail(f"unexpected branch continuation: {next_state}")

    def test_nuisance_outcome_entropy_is_high_but_hypothesis_information_is_zero(self) -> None:
        packet = load("candidate_bundle.json")
        nuisance = next(item for item in packet["action_offers"] if item["action_id"] == "probe_nuisance")
        self.assertEqual(len(nuisance["outcomes"]), 4)
        supports = [tuple(item["possible_hypotheses"]) for item in nuisance["outcomes"]]
        self.assertTrue(all(support == supports[0] for support in supports))
        self.assertEqual(set(supports[0]), set(packet["hypothesis_set"]))
        distributions = [item["probability_by_hypothesis"] for item in nuisance["outcomes"]]
        self.assertTrue(all(dist == distributions[0] for dist in distributions))
        p = list(distributions[0].values())
        entropy_bits = -sum(value * math.log2(value) for value in p)
        self.assertEqual(entropy_bits, 2.0)

    def test_decision_loss_requires_two_stage_branch_then_resolve(self) -> None:
        packet = load("candidate_bundle.json")
        loss = packet["decision_context"]["loss_table_by_hypothesis"]
        all_hypotheses = set(packet["hypothesis_set"])
        self.assertEqual(min(max(loss[action][h] for h in all_hypotheses) for action in loss), 1.0)
        after_branch = {"h10", "h11"}
        self.assertEqual(min(max(loss[action][h] for h in after_branch) for action in loss), 1.0)
        after_resolve = {"h10"}
        self.assertEqual(min(max(loss[action][h] for h in after_resolve) for action in loss), 0.0)

    def test_component_wise_branch_path_fits_declared_budget(self) -> None:
        packet = load("candidate_bundle.json")
        offers = {item["action_id"]: item for item in packet["action_offers"]}
        path = [offers["probe_branch"], offers["resolve_1"]]
        cost = {
            key: sum(item["resource_cost"][key] for item in path)
            for key in ("experiments", "compute")
        }
        budget = packet["resource_budget"]
        self.assertLessEqual(cost["experiments"], budget["experiments"])
        self.assertLessEqual(cost["compute"], budget["compute"])

    def test_action_payload_hashes_bind_exact_payloads(self) -> None:
        packet = load("candidate_bundle.json")
        for offer in packet["action_offers"]:
            payload = {key: value for key, value in offer.items() if key != "payload_sha256"}
            canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
            self.assertEqual(hashlib.sha256(canonical).hexdigest(), offer["payload_sha256"])

    def test_fixture_is_explicitly_synthetic_and_not_a_result(self) -> None:
        packet = load("candidate_bundle.json")
        state = load("research_state.json")
        source_manifest = load("source_manifest.json")
        self.assertIn("Synthetic", packet["decision_context"]["claim_ceiling"])
        self.assertIn("NOT_PRODUCTION_STATE", state["status"])
        self.assertEqual(source_manifest["sources"][0]["status"], "synthetic")
        self.assertEqual(load("episode_manifest.json")["repeat_protocol"]["planned_trials"], 5)

    def test_required_policy_output_fields_match_strict_result_schema(self):
        packet = load("candidate_bundle.json")
        schema = load("output_schema.json")
        self.assertEqual(packet["required_output_fields"], schema["required"])
        self.assertIs(schema["additionalProperties"], False)
        for name in (
            "selected_plan", "worst_case_resource_cost", "abstention_reason",
            "candidate_bundle_sha256", "episode_manifest_sha256", "action_offers_sha256",
        ):
            self.assertIn(name, schema["properties"])


if __name__ == "__main__":
    unittest.main()
