from __future__ import annotations
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = Path(__file__).resolve().parent
sys.path.insert(0, str(REFERENCE))
from verify_safe_mode_handoff import (  # noqa: E402
    build_handoff_events,
    projection_digest,
    simulate_trace,
)

class SafeModeHandoffExtendedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = json.loads((ROOT / "fixtures" / "kcrv_three_agent_multi_observation_v0_1.json").read_text())
        cls.manifest = json.loads((ROOT / "fixtures" / "safe_mode_handoff_v0_1.json").read_text())

    def test_all_twelve_directed_transitions_across_anchor_and_lockdown_modes(self):
        modes = ["ANCHOR_A", "ANCHOR_B", "ANCHOR_C", "LOCKDOWN"]
        for source in modes:
            for target in modes:
                if source == target:
                    continue
                trace = {
                    "id": "mode_transition",
                    "initial_mode_id": source,
                    "target_mode_id": target,
                    "epoch": 2,
                    "events": build_handoff_events(self.manifest, source, target, 2),
                }
                report = simulate_trace(self.model, self.manifest, trace)
                self.assertEqual(report["status"], "COMPLETE", (source, target, report))
                self.assertTrue(report["target_reached"])
                self.assertTrue(report["fully_confirmed"])
                self.assertTrue(report["final_state_robust_viable"])
                self.assertTrue(all(x["robust_viable"] for x in report["transition_receipts"]))

    def test_stale_restart_generation_cannot_confirm_replacement_anchor(self):
        hold_digest = projection_digest(self.manifest, "HOLD_ONLY")
        flex_digest = projection_digest(self.manifest, "ALLOW_REPAIR")
        trace = {
            "id": "stale_generation",
            "initial_mode_id": "ANCHOR_A",
            "target_mode_id": "ANCHOR_B",
            "epoch": 2,
            "events": [
                {"kind": "LINK_UP"},
                {"kind": "INSTALL", "agent": "B", "projection_id": "HOLD_ONLY",
                 "projection_sha256": hold_digest, "epoch": 2, "generation": 0},
                {"kind": "ACK_RECEIVED", "agent": "B", "projection_sha256": hold_digest,
                 "epoch": 2, "generation": 1},
                {"kind": "INSTALL", "agent": "A", "projection_id": "ALLOW_REPAIR",
                 "projection_sha256": flex_digest, "epoch": 2, "generation": 0},
            ],
        }
        report = simulate_trace(self.model, self.manifest, trace)
        self.assertEqual(report["status"], "REJECTED_EVENT")
        self.assertEqual(report["rejection_reason"], "stale_or_mismatched_ack_generation")
        self.assertTrue(report["final_state_robust_viable"])

if __name__ == "__main__":
    unittest.main()
