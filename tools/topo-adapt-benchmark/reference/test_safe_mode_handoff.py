from __future__ import annotations
import copy
import itertools
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = Path(__file__).resolve().parent
sys.path.insert(0, str(REFERENCE))
from verify_safe_mode_handoff import (  # noqa: E402
    ModeHandoffError,
    build_handoff_events,
    projection_digest,
    simulate_trace,
    validate_manifest,
    verify_projection_state,
    verify_protocol,
)

class SafeModeHandoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = json.loads((ROOT / "fixtures" / "kcrv_three_agent_multi_observation_v0_1.json").read_text())
        cls.manifest = json.loads((ROOT / "fixtures" / "safe_mode_handoff_v0_1.json").read_text())
        cls.agents = cls.model["agents"]
        cls.reports = {r["trace_id"]: r for r in verify_protocol(cls.model, cls.manifest)}

    def event_install(self, agent, projection_id, epoch=2, generation=0):
        return {"kind": "INSTALL", "agent": agent, "projection_id": projection_id,
                "projection_sha256": projection_digest(self.manifest, projection_id),
                "epoch": epoch, "generation": generation}

    def event_ack(self, agent, projection_id, epoch=2, generation=0, kind="ACK_RECEIVED", digest=None):
        return {"kind": kind, "agent": agent,
                "projection_sha256": digest or projection_digest(self.manifest, projection_id),
                "epoch": epoch, "generation": generation}

    def test_fixture_known_answers(self):
        self.assertEqual(len(self.reports), len(self.manifest["traces"]))
        self.assertTrue(all(r["final_state_robust_viable"] for r in self.reports.values()))

    def test_eight_projection_states_have_seven_safe_and_one_unsafe(self):
        states = list(itertools.product(["HOLD_ONLY", "ALLOW_REPAIR"], repeat=3))
        reports = [verify_projection_state(self.model, self.manifest, dict(zip(self.agents, state)))
                   for state in states]
        self.assertEqual(sum(r["robust_viable"] for r in reports), 7)
        self.assertEqual(sum(not r["robust_viable"] for r in reports), 1)
        all_flexible = verify_projection_state(self.model, self.manifest,
                                               {a: "ALLOW_REPAIR" for a in self.agents})
        self.assertFalse(all_flexible["robust_viable"])
        self.assertEqual(all_flexible["counterexample_count"], 1)

    def test_all_six_anchor_handoffs_are_safe_and_fully_confirmed(self):
        anchors = ["ANCHOR_A", "ANCHOR_B", "ANCHOR_C"]
        for source in anchors:
            for target in anchors:
                if source == target:
                    continue
                trace = {"id": "pairwise_handoff", "initial_mode_id": source,
                         "target_mode_id": target, "epoch": 2,
                         "events": build_handoff_events(self.manifest, source, target, 2)}
                report = simulate_trace(self.model, self.manifest, trace)
                self.assertEqual(report["status"], "COMPLETE", (source, target, report))
                self.assertTrue(report["fully_confirmed"])
                self.assertTrue(all(x["robust_viable"] for x in report["transition_receipts"]))

    def test_releasing_old_anchor_before_new_anchor_ack_is_rejected_without_mutation(self):
        trace = {"id": "wrong_order", "initial_mode_id": "ANCHOR_A", "target_mode_id": "ANCHOR_B",
                 "epoch": 2, "events": [{"kind": "LINK_UP"}, self.event_install("A", "ALLOW_REPAIR")]}
        report = simulate_trace(self.model, self.manifest, trace)
        self.assertEqual(report["status"], "REJECTED_EVENT")
        self.assertEqual(report["rejection_reason"], "replacement_anchor_not_acknowledged")
        self.assertEqual(report["projection_by_agent"], {"A": "HOLD_ONLY", "B": "ALLOW_REPAIR", "C": "ALLOW_REPAIR"})
        self.assertTrue(report["final_state_robust_viable"])

    def test_lost_ack_does_not_authorize_anchor_release(self):
        trace = {"id": "lost_ack", "initial_mode_id": "ANCHOR_A", "target_mode_id": "ANCHOR_B", "epoch": 2,
                 "events": [{"kind": "LINK_UP"}, self.event_install("B", "HOLD_ONLY"),
                           self.event_ack("B", "HOLD_ONLY", kind="ACK_LOST"),
                           self.event_install("A", "ALLOW_REPAIR")]}
        report = simulate_trace(self.model, self.manifest, trace)
        self.assertEqual(report["status"], "REJECTED_EVENT")
        self.assertEqual(report["rejection_reason"], "replacement_anchor_not_acknowledged")
        self.assertEqual(report["ack_lost_count"], 1)
        self.assertTrue(report["final_state_robust_viable"])

    def test_partition_after_anchor_ack_leaves_safe_partial_state(self):
        trace = {"id": "partition", "initial_mode_id": "ANCHOR_A", "target_mode_id": "ANCHOR_B", "epoch": 2,
                 "events": [{"kind": "LINK_UP"}, self.event_install("B", "HOLD_ONLY"),
                           self.event_ack("B", "HOLD_ONLY"), {"kind": "LINK_DOWN"}]}
        report = simulate_trace(self.model, self.manifest, trace)
        self.assertEqual(report["status"], "SAFE_PARTIAL")
        self.assertFalse(report["target_reached"])
        self.assertFalse(report["fully_confirmed"])
        self.assertTrue(report["final_state_robust_viable"])

    def test_restart_to_hold_preserves_safety_from_every_safe_projection_state(self):
        states = list(itertools.product(["HOLD_ONLY", "ALLOW_REPAIR"], repeat=3))
        safe_states = [s for s in states if verify_projection_state(
            self.model, self.manifest, dict(zip(self.agents, s))
        )["robust_viable"]]
        self.assertEqual(len(safe_states), 7)
        for state in safe_states:
            for agent in self.agents:
                trace = {"id": "restart_property", "initial_projection_by_agent": dict(zip(self.agents, state)),
                         "target_mode_id": "LOCKDOWN", "epoch": 2,
                         "events": [{"kind": "RESTART", "agent": agent}]}
                report = simulate_trace(self.model, self.manifest, trace)
                self.assertTrue(report["final_state_robust_viable"], (state, agent, report))
                self.assertEqual(report["status"], "SAFE_PARTIAL")

    def test_restart_invalidates_anchor_ack_and_reack_is_required(self):
        report = self.reports["restart_invalidates_anchor_ack_until_reattestation"]
        self.assertTrue(report["fully_confirmed"])
        self.assertEqual(report["generation_by_agent"]["B"], 1)

    def test_stale_projection_digest_is_rejected(self):
        self.assertEqual(self.reports["stale_projection_ack_rejected"]["rejection_reason"],
                         "stale_or_mismatched_projection_ack")

    def test_wrong_ack_epoch_is_rejected(self):
        trace = {"id": "stale_ack_epoch", "initial_mode_id": "ANCHOR_A", "target_mode_id": "ANCHOR_B",
                 "epoch": 2, "events": [{"kind": "LINK_UP"}, self.event_install("B", "HOLD_ONLY"),
                                          self.event_ack("B", "HOLD_ONLY", epoch=1)]}
        report = simulate_trace(self.model, self.manifest, trace)
        self.assertEqual(report["rejection_reason"], "stale_or_mismatched_ack_epoch")
        self.assertTrue(report["final_state_robust_viable"])

    def test_stale_install_epoch_is_rejected(self):
        trace = {"id": "stale_install_epoch", "initial_mode_id": "ANCHOR_A", "target_mode_id": "ANCHOR_B",
                 "epoch": 2, "events": [{"kind": "LINK_UP"}, self.event_install("B", "HOLD_ONLY", epoch=1)]}
        report = simulate_trace(self.model, self.manifest, trace)
        self.assertEqual(report["rejection_reason"], "stale_install_epoch")
        self.assertTrue(report["final_state_robust_viable"])

    def test_duplicate_same_projection_install_preserves_exact_ack(self):
        trace = {"id": "duplicate_install", "initial_mode_id": "ANCHOR_A", "target_mode_id": "ANCHOR_B",
                 "epoch": 2, "events": [{"kind": "LINK_UP"}, self.event_install("B", "HOLD_ONLY"),
                         self.event_ack("B", "HOLD_ONLY"), self.event_install("B", "HOLD_ONLY"),
                         self.event_install("A", "ALLOW_REPAIR"), self.event_ack("A", "ALLOW_REPAIR"),
                         self.event_ack("C", "ALLOW_REPAIR")]}
        report = simulate_trace(self.model, self.manifest, trace)
        self.assertEqual(report["status"], "COMPLETE")
        self.assertTrue(report["fully_confirmed"])

    def test_install_while_disconnected_is_rejected(self):
        report = self.reports["install_while_disconnected_rejected"]
        self.assertEqual(report["rejection_reason"], "install_requires_link_up")
        self.assertTrue(report["final_state_robust_viable"])

    def test_unknown_event_and_event_cap_return_unknown(self):
        trace = {"id": "unknown", "initial_mode_id": "ANCHOR_A", "target_mode_id": "ANCHOR_B",
                 "epoch": 2, "events": [{"kind": "MAGIC_COMMIT"}]}
        report = simulate_trace(self.model, self.manifest, trace)
        self.assertEqual(report["status"], "UNKNOWN_PROTOCOL")
        self.assertFalse(report["fully_confirmed"])
        bounded = simulate_trace(self.model, self.manifest, self.manifest["traces"][0], max_events=2)
        self.assertEqual(bounded["status"], "UNKNOWN_PROTOCOL")
        self.assertTrue(bounded["final_state_robust_viable"])

    def test_unsafe_initial_projection_is_not_admitted(self):
        trace = {"id": "unsafe_initial", "initial_projection_by_agent":
                 {a: "ALLOW_REPAIR" for a in self.agents}, "target_mode_id": "LOCKDOWN",
                 "epoch": 2, "events": []}
        report = simulate_trace(self.model, self.manifest, trace)
        self.assertEqual(report["status"], "UNSAFE_INITIAL_STATE")
        self.assertFalse(report["final_state_robust_viable"])

    def test_catalog_and_model_digest_mutations_fail_closed(self):
        changed = copy.deepcopy(self.manifest)
        changed["catalog_sha256"] = "0" * 64
        with self.assertRaisesRegex(ModeHandoffError, "mode_catalog_digest_mismatch"):
            validate_manifest(self.model, changed)
        changed = copy.deepcopy(self.manifest)
        changed["model_binding"]["model_sha256"] = "0" * 64
        with self.assertRaisesRegex(ModeHandoffError, "model_binding_digest_mismatch"):
            validate_manifest(self.model, changed)

    def test_non_monotonic_epoch_fails_closed(self):
        trace = {"id": "old_epoch", "initial_mode_id": "ANCHOR_A", "target_mode_id": "ANCHOR_B",
                 "epoch": self.manifest["initial_epoch"], "events": []}
        with self.assertRaisesRegex(ModeHandoffError, "epoch_not_monotonic"):
            simulate_trace(self.model, self.manifest, trace)

if __name__ == "__main__":
    unittest.main()
