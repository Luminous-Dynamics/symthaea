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

    def test_future_epoch_route_model_projection_and_generation_rejected(self):
        route = test_route("ANCHOR_A", "ANCHOR_B")
        event = next(e for e in build_events(route) if e["kind"] == "INSTALL")
        cases = [
            ("epoch", 3, "message_epoch_ahead"),
            ("route_sha256", "0" * 64, "route_digest_mismatch"),
            ("model_sha256", "0" * 64, "model_digest_mismatch"),
            ("generation", 1, "message_generation_ahead"),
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
        self.assertEqual(report["status"], "IN_PROGRESS")
        self.assertEqual(report["last_ignored_reason"], "message_phase_not_current")
        self.assertEqual(report["phase"], "NARROW")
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


    def test_ack_before_install_is_ignored_and_later_retry_completes(self):
        route = test_route("ANCHOR_A", "ANCHOR_B")
        events = build_events(route)
        engine = MigrationEngine(route, local_safe)
        engine.apply(events[0])
        premature_ack = next(e for e in events if e.get("kind") == "ACK_RECEIVED" and e.get("agent") == "B")
        report = engine.apply(premature_ack)
        self.assertEqual(report["status"], "IN_PROGRESS")
        self.assertEqual(report["last_ignored_reason"], "ack_for_uninstalled_projection")
        self.assertEqual(report["acknowledged_agents"], [])
        self.assertTrue(report["final_state_robust_viable"])
        for event in events[1:]:
            report = engine.apply(event)
            self.assertNotEqual(report["status"], "REJECTED_EVENT")
        self.assertEqual(engine.status, "COMPLETE")

    def test_old_epoch_message_is_ignored_without_poisoning_transaction(self):
        route = test_route("ANCHOR_A", "ANCHOR_B")
        event = next(e for e in build_events(route) if e.get("kind") == "INSTALL")
        engine = MigrationEngine(route, local_safe)
        engine.apply({"kind": "LINK_UP"})
        report = engine.apply({**event, "epoch": 0})
        self.assertEqual(report["status"], "IN_PROGRESS")
        self.assertEqual(report["last_ignored_reason"], "message_epoch_stale")
        self.assertEqual(report["ignored_stale_event_count"], 1)
        self.assertTrue(report["final_state_robust_viable"])

    def test_late_duplicate_from_narrow_phase_is_ignored_during_expand(self):
        route = test_route("ANCHOR_A", "ANCHOR_B")
        events = build_events(route)
        engine = MigrationEngine(route, local_safe)
        for event in events:
            if engine.phase == "EXPAND":
                break
            engine.apply(event)
        self.assertEqual(engine.phase, "EXPAND")
        late_duplicate = next(e for e in events if e.get("kind") == "INSTALL" and e.get("phase") == "NARROW")
        before = engine.snapshot()["current_action_sets"]
        after = engine.apply(dict(late_duplicate))
        self.assertEqual(after["status"], "IN_PROGRESS")
        self.assertEqual(after["last_ignored_reason"], "message_phase_not_current")
        self.assertEqual(after["current_action_sets"], before)
        self.assertTrue(after["final_state_robust_viable"])

    def test_stale_previous_edge_ack_is_ignored_on_next_edge(self):
        route = test_route("SOURCE", "TARGET", ["SOURCE", "ANCHOR_A", "ANCHOR_C", "TARGET"])
        engine = MigrationEngine(route, local_safe)
        for event in build_events(route):
            engine.apply(event)
            if engine.edge_index == 1 and engine.phase == "NARROW":
                agent = "A"
                projection = engine.current[agent]
                stale = {
                    "kind": "ACK_RECEIVED",
                    "agent": agent,
                    "phase": "NARROW",
                    "epoch": engine.epoch,
                    "edge_index": 0,
                    "generation": engine.generations[agent],
                    "route_sha256": route.route_sha256,
                    "model_sha256": route.model_sha256,
                    "allowed_actions": list(projection),
                    "projection_sha256": route.projection_sha256(agent, projection),
                }
                report = engine.apply(stale)
                self.assertEqual(report["status"], "IN_PROGRESS")
                self.assertEqual(report["last_ignored_reason"], "message_edge_stale")
                self.assertTrue(report["final_state_robust_viable"])
                return
        self.fail("did not observe the second route edge")

    def test_all_narrow_install_and_ack_interleavings_are_safe(self):
        route = test_route("ANCHOR_A", "LOCKDOWN")
        events = build_events(route)
        installs = [e for e in events if e.get("phase") == "NARROW" and e["kind"] == "INSTALL"]
        acks = [e for e in events if e.get("phase") == "NARROW" and e["kind"] == "ACK_RECEIVED"]
        self.assertEqual({e["agent"] for e in installs}, {"B", "C"})
        for install_order in itertools.permutations(installs):
            for ack_order in itertools.permutations(acks):
                engine = MigrationEngine(route, local_safe)
                engine.apply({"kind": "LINK_UP"})
                for event in list(install_order) + list(ack_order):
                    report = engine.apply(event)
                    self.assertNotEqual(report["status"], "REJECTED_EVENT", (event, report))
                    self.assertTrue(report["final_state_robust_viable"])
                self.assertEqual(engine.status, "COMPLETE")

    def test_all_expand_install_and_ack_interleavings_are_safe(self):
        route = test_route("LOCKDOWN", "ANCHOR_A")
        events = build_events(route)
        prefix = [events[0]] + [e for e in events if e.get("phase") == "NARROW"]
        expand_installs = [e for e in events if e.get("phase") == "EXPAND" and e["kind"] == "INSTALL"]
        expand_acks = [e for e in events if e.get("phase") == "EXPAND" and e["kind"] == "ACK_RECEIVED"]
        self.assertEqual({e["agent"] for e in expand_installs}, {"B", "C"})
        for install_order in itertools.permutations(expand_installs):
            for ack_order in itertools.permutations(expand_acks):
                engine = MigrationEngine(route, local_safe)
                for event in prefix:
                    report = engine.apply(event)
                    self.assertTrue(report["final_state_robust_viable"])
                self.assertEqual(engine.phase, "EXPAND")
                for event in list(install_order) + list(ack_order):
                    report = engine.apply(event)
                    self.assertNotEqual(report["status"], "REJECTED_EVENT", (event, report))
                    self.assertTrue(report["final_state_robust_viable"])
                self.assertEqual(engine.status, "COMPLETE")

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
                "naive_agent_order_schedule_count": 2052,
                "naive_agent_order_safe_schedule_count": 1668,
                "naive_agent_order_unsafe_schedule_count": 384,
                "naive_pairs_with_unsafe_agent_order": 144,
                "naive_pairs_safe_under_all_agent_orders": 198,
                "naive_pairs_unsafe_under_all_agent_orders": 0,
                "naive_unsafe_order_histogram_by_pair": {"0": 198, "2": 48, "3": 96},
            },
        }
        report = verify_all_pair_migrations(self.model, fixture)
        self.assertEqual(report["completed_transactions"], 342)
        self.assertEqual(report["unsafe_prefixes"], 0)
        self.assertEqual(report["ack_loss_recovered"], report["ack_loss_trials"])
        self.assertEqual(report["restart_recovered"], report["restart_trials"])
        self.assertEqual(report["naive_agent_order_unsafe_schedule_count"], 384)
        self.assertEqual(report["naive_pairs_with_unsafe_agent_order"], 144)
        self.assertEqual(report["naive_unsafe_order_histogram_by_pair"],
                         {"0": 198, "2": 48, "3": 96})


if __name__ == "__main__":
    unittest.main(verbosity=2)
