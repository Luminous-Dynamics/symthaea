"""Adversarial tests for the finite protocol-knowledge fixture."""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from verify_protocol_knowledge_fixture import ProtocolModelError, verify_manifest, verify_manifest_json


FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "protocol_knowledge_known_answers_v0_1.json"


class ProtocolKnowledgeFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.document = json.loads(FIXTURE.read_text(encoding="utf-8"))
        cls.reports = {row["trace_id"]: row for row in verify_manifest(cls.document)}

    def test_committed_fixture_matches_all_known_answers(self) -> None:
        self.assertEqual(set(self.reports), {"full_delivery", "final_ack_lost", "commit_lost"})

    def test_full_delivery_creates_one_more_knowledge_level_not_common_knowledge(self) -> None:
        report = self.reports["full_delivery"]
        self.assertTrue(report["B_received_commit"])
        self.assertTrue(report["A_knows_P"])
        self.assertTrue(report["B_knows_P"])
        self.assertFalse(report["B_knows_A_knows_P"])
        self.assertFalse(report["common_knowledge_P"])

    def test_final_ack_loss_prevents_sender_knowing_commit_was_received(self) -> None:
        report = self.reports["final_ack_lost"]
        self.assertTrue(report["B_received_commit"])
        self.assertFalse(report["A_knows_P"])

    def test_commit_loss_means_a_send_is_not_a_delivery(self) -> None:
        report = self.reports["commit_lost"]
        self.assertEqual(report["sent_message_count"], 3)
        self.assertFalse(report["B_received_commit"])
        self.assertFalse(report["A_knows_P"])

    def test_dropped_final_ack_still_consumes_send_resource(self) -> None:
        report = self.reports["final_ack_lost"]
        self.assertEqual(report["sent_message_count"], 4)
        self.assertEqual(report["delivered_message_count"], 3)
        self.assertEqual(report["resource_debit_units"], 4)
        self.assertEqual(report["terminal_remaining_units"], 8)
        self.assertTrue(report["reserve_preserved"])

    def test_commit_loss_still_charges_all_three_sends(self) -> None:
        report = self.reports["commit_lost"]
        self.assertEqual(report["resource_debit_units"], 3)
        self.assertEqual(report["terminal_remaining_units"], 9)

    def test_delivery_before_send_is_rejected(self) -> None:
        changed = copy.deepcopy(self.document)
        events = changed["traces"][0]["events"]
        events[0], events[1] = events[1], events[0]
        with self.assertRaisesRegex(ProtocolModelError, "delivery_before_send"):
            verify_manifest(changed)

    def test_wrong_delivery_recipient_is_rejected(self) -> None:
        changed = copy.deepcopy(self.document)
        delivery = changed["traces"][0]["events"][5]
        delivery["actor"] = "A"
        with self.assertRaisesRegex(ProtocolModelError, "event_actor_mismatch"):
            verify_manifest(changed)

    def test_duplicate_delivery_is_rejected(self) -> None:
        changed = copy.deepcopy(self.document)
        trace = changed["traces"][0]
        duplicate = copy.deepcopy(trace["events"][5])
        duplicate["time"] = 6
        trace["events"].insert(6, duplicate)
        for i, event in enumerate(trace["events"]):
            if i >= 7:
                event["time"] += 1
        with self.assertRaisesRegex(ProtocolModelError, "duplicate_delivery"):
            verify_manifest(changed)

    def test_ack_cannot_be_sent_before_prepare_is_received(self) -> None:
        changed = copy.deepcopy(self.document)
        events = changed["traces"][0]["events"]
        events.remove(events[1])
        with self.assertRaisesRegex(ProtocolModelError, "send_before_prerequisite"):
            verify_manifest(changed)

    def test_message_sender_endpoint_is_checked(self) -> None:
        changed = copy.deepcopy(self.document)
        send = changed["traces"][0]["events"][2]
        send["actor"] = "A"
        with self.assertRaisesRegex(ProtocolModelError, "event_actor_mismatch"):
            verify_manifest(changed)

    def test_local_view_does_not_include_evaluator_trace_identifier(self) -> None:
        from verify_protocol_knowledge_fixture import build_local_view
        messages = self.document["messages"]
        trace = self.document["traces"][0]
        view_a = build_local_view("A", trace, messages)
        view_b = build_local_view("B", trace, messages)
        self.assertNotIn("full_delivery", repr(view_a))
        self.assertNotIn("full_delivery", repr(view_b))
        self.assertNotIn(("send", "ack"), view_a)
        self.assertNotIn(("send", "final_ack"), view_a)
        self.assertNotIn(("deliver", "final_ack"), view_b)

    def test_json_entrypoint_checks_the_same_committed_fixture(self) -> None:
        payload = FIXTURE.read_text(encoding="utf-8")
        self.assertEqual(len(verify_manifest_json(payload)), 3)


if __name__ == "__main__":
    unittest.main()
