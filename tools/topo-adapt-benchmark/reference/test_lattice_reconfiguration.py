from __future__ import annotations

import copy
import itertools
import unittest

from verify_three_agent_kcrv import canonical_digest
from verify_safe_mode_lattice import enumerate_safe_modes, rectangle_key
from verify_lattice_reconfiguration import (
    MigrationEngine,
    Route,
    build_events,
    resume_events,
    verify_all_pair_migrations,
)

AGENTS = ["A", "B", "C"]
HOLD = ("hold",)
REPAIR = ("repair",)
BOTH = ("hold", "repair")


def synthetic_model():
    actions = {agent: ["hold", "repair"] for agent in AGENTS}
    worlds = [{"id": "w0", "observations": {agent: "o0" for agent in AGENTS}}]
    rows = []
    for vector in itertools.product(*(actions[a] for a in AGENTS)):
        debit = sum(action == "repair" for action in vector)
        rows.append({
            "world_id": "w0",
            "actions": dict(zip(AGENTS, vector)),
            "outcomes": [{
                "id": "known",
                "invariant_holds": vector != ("repair", "repair", "repair"),
                "resource_debit_units": debit,
                "terminal_reserve_units": 10 - debit,
                "service_progress_units": debit,
            }],
        })
    return {
        "schema_version": "topo_adapt_kcrv_three_agent_multi_observation_v0_1",
        "description": "Synthetic protocol test model only; all joint actions except triple-repair are safe.",
        "agents": AGENTS,
        "actions": actions,
        "observation_fields": {agent: "mode" for agent in AGENTS},
        "budget": {
            "initial_resource_units": 10,
            "minimum_terminal_reserve_units": 0,
            "repair_cost_units": 1,
        },
        "worlds": worlds,
        "joint_outcomes": rows,
        "fallback_policy": {agent: {"o0": "hold"} for agent in AGENTS},
        "expected": {},
    }


def synthetic_modes():
    return {
        "ANCHOR_A": {"A": HOLD, "B": BOTH, "C": BOTH},
        "ANCHOR_B": {"A": BOTH, "B": HOLD, "C": BOTH},
        "ANCHOR_C": {"A": BOTH, "B": BOTH, "C": HOLD},
        "LOCKDOWN": {"A": HOLD, "B": HOLD, "C": HOLD},
        "SOURCE": {"A": HOLD, "B": HOLD, "C": REPAIR},
        "TARGET": {"A": REPAIR, "B": REPAIR, "C": HOLD},
    }


def mode_record(agents, mode_id, action_sets):
    return {
        "mode_id": mode_id,
        "action_sets": {a: list(action_sets[a]) for a in agents},
    }


def test_route(source, target, path=None):
    modes = synthetic_modes()
    path = path or [source, target]
    return Route.build(AGENTS, path, modes, canonical_digest({"test_model": "all-but-triple-repair"}))


def local_safe(state):
    return all(
        vector != ("repair", "repair", "repair")
        for vector in itertools.product(*(state[a] for a in AGENTS))
    )


class LatticeReconfigurationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = synthetic_model()
        cls.model_sha = canonical_digest(cls.model)
        cls.enumeration = enumerate_safe_modes(cls.model)
        cls.modes = cls.enumeration["safe_modes"]

    def test_direct_anchor_handoff(self):
        route = test_route("ANCHOR_A", "ANCHOR_B")
        engine = MigrationEngine(route, local_safe)
        for event in build_events(route):
            snap = engine.apply(event)
            self.assertTrue(snap["final_state_robust_viable"])
            self.assertNotIn(snap["status"], {"REJECTED_EVENT", "UNKNOWN_PROTOCOL"})
        self.assertEqual(engine.status, "COMPLETE")
        self.assertEqual(engine.receipts[0]["all_target_projections_acknowledged"], True)

    def test_three_edge_route_with_no_direct_intersection(self):
        route = test_route("SOURCE", "TARGET", ["SOURCE", "ANCHOR_A", "ANCHOR_C", "TARGET"])
        self.assertEqual(len(route.mode_path) - 1, 3)
        engine = MigrationEngine(route, local_safe)
        for event in build_events(route):
            engine.apply(event)
            self.assertTrue(engine.snapshot()["final_state_robust_viable"])
        self.assertEqual(engine.status, "COMPLETE")
        self.assertEqual(engine.edge_index, 3)

    def test_ack_loss_does_not_advance_barrier_and_resume_recovers(self):
        route = test_route("ANCHOR_A", "ANCHOR_B")
        events = build_events(route)
        engine = MigrationEngine(route, local_safe)
        for event in events[:3]:
            engine.apply(event)
        lost = next(e for e in events if e["kind"] == "ACK_RECEIVED" and e["agent"] == "B")
        report = engine.apply({**lost, "kind": "ACK_LOST"})
        self.assertEqual(engine.phase, "NARROW")
        self.assertTrue(report["final_state_robust_viable"])
        resume_events(engine)
        self.assertEqual(engine.status, "COMPLETE")

    def test_partition_preserves_safe_partial_state_and_resume_reconnects(self):
        route = test_route("ANCHOR_A", "ANCHOR_B")
        engine = MigrationEngine(route, local_safe)
        events = build_events(route)
        for event in events[:3]:
            engine.apply(event)
        engine.apply({"kind": "LINK_DOWN"})
        self.assertFalse(engine.link_up)
        self.assertTrue(engine.snapshot()["final_state_robust_viable"])
        recovery = resume_events(engine)
        self.assertEqual(recovery[0]["kind"], "LINK_UP")
        self.assertEqual(engine.status, "COMPLETE")

    def test_restart_during_narrowing_uses_source_projection(self):
        route = test_route("ANCHOR_A", "ANCHOR_B")
        engine = MigrationEngine(route, local_safe)
        events = build_events(route)
        engine.apply(events[0])
        engine.apply(events[1])  # narrow B
        snap = engine.apply({"kind": "RESTART", "agent": "B"})
        self.assertEqual(tuple(snap["current_action_sets"]["B"]), BOTH)
        self.assertEqual(snap["generation_by_agent"]["B"], 1)
        self.assertTrue(snap["final_state_robust_viable"])
        resume_events(engine)
        self.assertEqual(engine.status, "COMPLETE")

    def test_restart_during_expansion_uses_bridge_and_recovers(self):
        route = test_route("LOCKDOWN", "ANCHOR_A")
        engine = MigrationEngine(route, local_safe)
        events = build_events(route)
        for event in events:
            engine.apply(event)
            if engine.phase == "EXPAND":
                break
        self.assertEqual(engine.phase, "EXPAND")
        snap = engine.apply({"kind": "RESTART", "agent": "A"})
        # A's target and bridge are both HOLD, so restart requires a new ACK,
        # not a new INSTALL.
        self.assertEqual(tuple(snap["current_action_sets"]["A"]), HOLD)
        self.assertTrue(snap["final_state_robust_viable"])
        resume_events(engine)
        self.assertEqual(engine.status, "COMPLETE")

    def test_duplicate_install_and_ack_are_idempotent(self):
        route = test_route("ANCHOR_A", "ANCHOR_B")
        events = build_events(route)
        engine = MigrationEngine(route, local_safe)
        engine.apply(events[0])
        engine.apply(events[1])
        ack_b = next(e for e in events if e.get("kind") == "ACK_RECEIVED" and e.get("agent") == "B")
        first = engine.apply(ack_b)
        duplicate_install = engine.apply(events[1])
        duplicate_ack = engine.apply(ack_b)
        self.assertIn("B", first["acknowledged_agents"])
        self.assertIn("B", duplicate_install["acknowledged_agents"])
        self.assertIn("B", duplicate_ack["acknowledged_agents"])
        self.assertTrue(duplicate_ack["final_state_robust_viable"])

    def test_stale_epoch_route_model_projection_and_generation_rejected(self):
        route = test_route("ANCHOR_A", "ANCHOR_B")
        event = next(e for e in build_events(route) if e["kind"] == "INSTALL")
        cases = [
            ("epoch", 3, "stale_or_mismatched_epoch"),
            ("route_sha256", "0" * 64, "route_digest_mismatch"),
            ("model_sha256", "0" * 64, "model_digest_mismatch"),
            ("generation", 1, "stale_or_mismatched_generation"),
            ("projection_sha256", "0" * 64, "install_projection_digest_mismatch"),
        ]
        for field, value, expected in cases:
            engine = MigrationEngine(route, local_safe)
            engine.apply({"kind": "LINK_UP"})
            report = engine.apply({**event, field: value})
            self.assertEqual(report["status"], "REJECTED_EVENT")
            self.assertEqual(report["rejection_reason"], expected)
            self.assertTrue(report["final_state_robust_viable"])

    def test_expansion_cannot_begin_before_all_bridge_acks(self):
        route = test_route("ANCHOR_A", "ANCHOR_B")
        events = build_events(route)
        engine = MigrationEngine(route, local_safe)
        engine.apply(events[0])
        premature = next(e for e in events if e.get("kind") == "INSTALL" and e.get("phase") == "EXPAND")
        report = engine.apply(premature)
        self.assertEqual(report["status"], "REJECTED_EVENT")
        self.assertEqual(report["rejection_reason"], "install_phase_mismatch")
        self.assertTrue(report["final_state_robust_viable"])

    def test_unknown_event_and_event_cap_are_unknown_not_success(self):
        route = test_route("ANCHOR_A", "ANCHOR_B")
        engine = MigrationEngine(route, local_safe)
        report = engine.apply({"kind": "UNKNOWN_ACTION"})
        self.assertEqual(report["status"], "UNKNOWN_PROTOCOL")
        capped = MigrationEngine(route, local_safe, max_events=1)
        capped.apply({"kind": "LINK_UP"})
        report = capped.apply({"kind": "LINK_DOWN"})
        self.assertEqual(report["status"], "UNKNOWN_PROTOCOL")
        self.assertEqual(report["rejection_reason"], "event_cap_exceeded")
        self.assertTrue(report["final_state_robust_viable"])

    def test_all_pair_protocol_and_fault_injection_known_answers(self):
        fixture = {
            "schema_version": "topo_adapt_lattice_reconfiguration_v0_1",
            "model_binding": {
                "schema_version": self.model["schema_version"],
                "model_sha256": self.model_sha,
            },
            "protocol": {"epoch": 1, "max_events_per_transaction": 10000},
            "expected": {
                "safe_mode_count": 19,
                "ordered_mode_pairs": 342,
                "completed_transactions": 342,
                "route_edge_histogram": {"1": 138, "2": 180, "3": 24},
                "max_route_edges": 3,
                "install_events": 1076,
                "acknowledgement_events": 2248,
                "control_messages": 3324,
                "maximum_events_per_route": 22,
                "event_prefixes_checked": 4008,
                "unsafe_prefixes": 0,
                "ack_loss_trials": 2248,
                "ack_loss_recovered": 2248,
                "restart_trials": 9972,
                "restart_recovered": 9972,
            },
        }
        report = verify_all_pair_migrations(self.model, fixture)
        self.assertEqual(report["completed_transactions"], 342)
        self.assertEqual(report["unsafe_prefixes"], 0)
        self.assertEqual(report["ack_loss_recovered"], report["ack_loss_trials"])
        self.assertEqual(report["restart_recovered"], report["restart_trials"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
