from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from verify_temporal_contract_switching import (
    ContractSwitchError,
    ProtocolTransaction,
    canonical_digest,
    masks_for_state,
    verify_temporal_contract_switching,
)

ROOT = Path(__file__).resolve().parents[1]
MODEL = json.loads((ROOT / "fixtures" / "temporal_contract_switching_v0_1.json").read_text())["model"]
FIXTURE = json.loads((ROOT / "fixtures" / "temporal_contract_switching_protocol_v0_1.json").read_text())
AGENTS = MODEL["agents"]
CONTRACTS = {row["contract_id"]: row for row in MODEL["contracts"]}


class TemporalContractSwitchingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = verify_temporal_contract_switching(MODEL, FIXTURE)

    def transaction(self, max_events=1000):
        source = CONTRACTS["ABC"]["priority_order"]
        target = CONTRACTS["BCA"]["priority_order"]
        state = {"active": None, "cursor": "A"}
        target_state = {"active": None, "cursor": "B"}
        route_sha = canonical_digest({"test": "ABC-to-BCA", "state": state})
        return ProtocolTransaction(
            AGENTS, source, target, state, target_state,
            canonical_digest(MODEL), route_sha, 1, max_events,
        )

    def test_complete_known_answer_fixture(self):
        self.assertEqual(self.report["search_status"], "COMPLETE")
        self.assertEqual(self.report["stateful_transactions"], 36)
        self.assertEqual(self.report["protocol_unsafe_prefixes"], 0)

    def test_naive_endpoint_replacement_has_unsafe_interleavings(self):
        self.assertEqual(self.report["naive_direct_update_schedule_count"], 216)
        self.assertEqual(self.report["naive_direct_update_unsafe_schedule_count"], 54)
        self.assertEqual(self.report["naive_direct_update_safe_schedule_count"], 162)

    def test_bridge_is_safe_for_every_agent_install_order(self):
        self.assertEqual(self.report["bridge_install_order_schedule_count"], 432)
        self.assertEqual(self.report["bridge_intermediate_prefixes_checked"], 1296)
        self.assertEqual(self.report["bridge_unsafe_prefixes"], 0)

    def test_all_event_prefixes_are_safe(self):
        self.assertEqual(self.report["protocol_event_prefixes_checked"], 432)
        self.assertEqual(self.report["protocol_unsafe_prefixes"], 0)

    def test_single_ack_loss_is_explicitly_retried(self):
        self.assertEqual(self.report["ack_loss_trials"], 216)
        self.assertEqual(self.report["ack_loss_recovered"], 216)
        self.assertEqual(self.report["ack_loss_extra_control_events"], 216)

    def test_restart_at_every_nonterminal_prefix_and_participant(self):
        self.assertEqual(self.report["restart_prefix_participant_trials"], 1188)
        self.assertEqual(self.report["restart_recovered"], 1188)
        self.assertEqual(self.report["maximum_restart_recovery_control_events"], 19)

    def test_temporal_round_robin_liveness_under_compliant_service(self):
        self.assertEqual(self.report["temporal_liveness_checks"], 9)
        self.assertEqual(self.report["temporal_liveness_failures"], 0)

    def test_model_digest_mismatch_fails_closed(self):
        changed = copy.deepcopy(FIXTURE)
        changed["model_binding"]["model_sha256"] = "0" * 64
        with self.assertRaisesRegex(ContractSwitchError, "model_digest_mismatch"):
            verify_temporal_contract_switching(MODEL, changed)

    def test_event_cap_returns_unknown_not_partial_success(self):
        tx = self.transaction(max_events=2)
        tx.install("A", "NARROW", 0, tx.model_sha, tx.route_sha, tx.epoch)
        tx.install("B", "NARROW", 0, tx.model_sha, tx.route_sha, tx.epoch)
        result = tx.install("C", "NARROW", 0, tx.model_sha, tx.route_sha, tx.epoch)
        self.assertEqual(result, "UNKNOWN_EVENT_CAP")
        self.assertNotEqual(tx.status, "COMPLETE")

    def test_ack_before_install_is_rejected(self):
        tx = self.transaction()
        result = tx.ack("A", "NARROW", 0, tx.model_sha, tx.route_sha, tx.epoch)
        self.assertEqual(result, "REJECTED_ACK_WITHOUT_INSTALL")

    def test_stale_generation_ack_is_ignored_after_restart(self):
        tx = self.transaction()
        tx.install("A", "NARROW", 0, tx.model_sha, tx.route_sha, tx.epoch)
        tx.restart("A")
        result = tx.ack("A", "NARROW", 0, tx.model_sha, tx.route_sha, tx.epoch)
        self.assertEqual(result, "IGNORED_STALE")

    def test_future_epoch_message_is_rejected(self):
        tx = self.transaction()
        result = tx.install("A", "NARROW", 0, tx.model_sha, tx.route_sha, tx.epoch + 1)
        self.assertEqual(result, "REJECTED_FUTURE_EPOCH")

    def test_old_epoch_message_is_ignored(self):
        tx = self.transaction()
        result = tx.install("A", "NARROW", 0, tx.model_sha, tx.route_sha, tx.epoch - 1)
        self.assertEqual(result, "IGNORED_STALE")

    def test_bad_digest_is_rejected(self):
        tx = self.transaction()
        result = tx.install("A", "NARROW", 0, "0" * 64, tx.route_sha, tx.epoch)
        self.assertEqual(result, "REJECTED_DIGEST")

    def test_duplicate_install_is_idempotent_in_projection(self):
        tx = self.transaction()
        tx.install("A", "NARROW", 0, tx.model_sha, tx.route_sha, tx.epoch)
        first = set(tx.current["A"])
        tx.install("A", "NARROW", 0, tx.model_sha, tx.route_sha, tx.epoch)
        self.assertEqual(tx.current["A"], first)


if __name__ == "__main__":
    unittest.main(verbosity=2)
