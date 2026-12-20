from __future__ import annotations

import copy
import itertools
import unittest

from verify_three_agent_kcrv import canonical_digest
from verify_safe_mode_lattice import (
    ModeLatticeError,
    SafetyOracle,
    compile_transition,
    enumerate_safe_modes,
    intersection_bridge,
    rectangle_key,
    verify_edge_handoff,
    verify_mode_lattice,
)


def synthetic_model():
    agents = ["A", "B", "C"]
    actions = {agent: ["hold", "repair"] for agent in agents}
    worlds = [{
        "id": "w0",
        "observations": {agent: "o0" for agent in agents},
    }]
    rows = []
    for vector in itertools.product(*(actions[a] for a in agents)):
        debit = sum(action == "repair" for action in vector)
        rows.append({
            "world_id": "w0",
            "actions": dict(zip(agents, vector)),
            "outcomes": [{
                "id": "deterministic",
                "invariant_holds": vector != ("repair", "repair", "repair"),
                "resource_debit_units": debit,
                "terminal_reserve_units": 10 - debit,
                "service_progress_units": debit,
            }],
        })
    return {
        "schema_version": "topo_adapt_kcrv_three_agent_multi_observation_v0_1",
        "description": "Synthetic one-world envelope fixture for unit tests only.",
        "agents": agents,
        "actions": actions,
        "observation_fields": {agent: "mode" for agent in agents},
        "budget": {
            "initial_resource_units": 10,
            "minimum_terminal_reserve_units": 0,
            "repair_cost_units": 1,
        },
        "worlds": worlds,
        "joint_outcomes": rows,
        "fallback_policy": {agent: {"o0": "hold"} for agent in agents},
        "expected": {},
    }


def synthetic_fixture(model):
    return {
        "schema_version": "topo_adapt_safe_mode_lattice_v0_1",
        "model_binding": {
            "schema_version": model["schema_version"],
            "model_sha256": canonical_digest(model),
        },
        "enumeration": {
            "max_candidate_rectangles": 10000,
            "max_directed_pairs": 50000,
        },
        "expected": {
            "candidate_rectangle_count": 27,
            "safe_mode_count": 19,
            "unsafe_rectangle_count": 8,
            "directed_pair_count": 342,
            "direct_bridge_pair_count": 138,
            "no_direct_bridge_pair_count": 204,
            "reachable_pair_count": 342,
            "disconnected_pair_count": 0,
            "maximum_shortest_path_edges": 3,
            "path_length_histogram": {"1": 138, "2": 180, "3": 24},
            "total_edges_across_routes": 570,
            "total_narrowing_installs": 558,
            "total_expansion_installs": 558,
            "total_projection_installs": 1116,
            "maximum_projection_installs_per_route": 7,
            "route_projection_install_histogram": {
                "1": 60, "2": 66, "3": 60, "4": 72, "5": 54, "6": 24, "7": 6
            },
            "all_transition_partials_safe": True,
        },
        "selected_transition": {
            "source_action_sets": {"A": ["hold"], "B": ["hold"], "C": ["repair"]},
            "target_action_sets": {"A": ["repair"], "B": ["repair"], "C": ["hold"]},
            "expected_shortest_path_edges": 3,
        },
    }


def mode_id(agents, mapping):
    return rectangle_key(agents, {a: tuple(mapping[a]) for a in agents})


class SafeModeLatticeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = synthetic_model()
        cls.fixture = synthetic_fixture(cls.model)
        cls.agents = cls.model["agents"]
        cls.oracle = SafetyOracle(cls.model)
        cls.enumeration = enumerate_safe_modes(cls.model)
        cls.modes = cls.enumeration["safe_modes"]

    def test_known_answer_full_lattice(self):
        report = verify_mode_lattice(self.model, self.fixture)
        self.assertEqual(report["search_status"], "COMPLETE")
        self.assertEqual(report["safe_mode_count"], 19)
        self.assertEqual(report["reachable_pair_count"], 342)
        self.assertEqual(report["maximum_shortest_path_edges"], 3)
        self.assertTrue(report["all_transition_partials_safe"])
        selected = report["selected_transition"]
        self.assertFalse(selected["direct_bridge_available"])
        self.assertEqual(selected["shortest_path_edges"], 3)
        self.assertTrue(selected["all_partial_states_safe"])

    def test_candidate_rectangles_partition_into_19_safe_and_8_unsafe(self):
        self.assertEqual(self.enumeration["candidate_rectangle_count"], 27)
        self.assertEqual(len(self.modes), 19)
        self.assertEqual(self.enumeration["unsafe_rectangle_count"], 8)

    def test_all_flexible_rectangle_is_unsafe(self):
        rectangle = {a: ("hold", "repair") for a in self.agents}
        report = self.oracle.check(rectangle)
        self.assertFalse(report["robust_viable"])
        self.assertEqual(report["unsafe_joint_action_count"], 1)
        self.assertEqual(report["unsafe_counterexamples"][0]["joint_action"],
                         {"A": "repair", "B": "repair", "C": "repair"})

    def test_downward_restrictions_of_safe_mode_remain_safe(self):
        for mode in self.modes:
            base = {a: tuple(mode["action_sets"][a]) for a in self.agents}
            for selected in itertools.product(*[
                [tuple(s) for r in range(1, len(base[a]) + 1)
                 for s in itertools.combinations(base[a], r)]
                for a in self.agents
            ]):
                restricted = {a: selected[i] for i, a in enumerate(self.agents)}
                self.assertTrue(self.oracle.check(restricted)["robust_viable"],
                                (mode["mode_id"], restricted))

    def test_intersection_returns_explicit_empty_coordinates(self):
        source = {"A": ("hold",), "B": ("hold",), "C": ("repair",)}
        target = {"A": ("repair",), "B": ("repair",), "C": ("hold",)}
        bridge, empty = intersection_bridge(self.agents, source, target)
        self.assertIsNone(bridge)
        self.assertEqual(empty, ["A", "B", "C"])

    def test_direct_bridge_is_safe_and_every_partial_install_is_safe(self):
        source = {"A": ("hold",), "B": ("hold", "repair"), "C": ("hold", "repair")}
        target = {"A": ("hold", "repair"), "B": ("hold",), "C": ("hold", "repair")}
        report = verify_edge_handoff(self.oracle, source, target)
        self.assertEqual(report["status"], "SAFE_BRIDGE")
        self.assertTrue(report["all_partial_states_safe"])
        self.assertEqual(report["bridge_action_sets"], {"A": ["hold"], "B": ["hold"], "C": ["hold", "repair"]})

    def test_no_direct_bridge_routes_through_intermediate_safe_modes(self):
        source = {"A": ("hold",), "B": ("hold",), "C": ("repair",)}
        target = {"A": ("repair",), "B": ("repair",), "C": ("hold",)}
        source_id = mode_id(self.agents, source)
        target_id = mode_id(self.agents, target)
        report = compile_transition(self.oracle, self.modes, source_id, target_id)
        self.assertEqual(report["status"], "SAFE_ROUTE")
        self.assertEqual(report["edge_count"], 3)
        self.assertEqual(len(report["mode_path"]), 4)
        self.assertTrue(report["all_partial_states_safe"])

    def test_all_ordered_safe_mode_pairs_have_a_route(self):
        report = verify_mode_lattice(self.model, self.fixture)
        self.assertEqual(report["directed_pair_count"], 19 * 18)
        self.assertEqual(report["direct_bridge_pair_count"], 138)
        self.assertEqual(report["no_direct_bridge_pair_count"], 204)
        self.assertEqual(report["disconnected_pair_count"], 0)

    def test_path_length_distribution(self):
        report = verify_mode_lattice(self.model, self.fixture)
        self.assertEqual(report["path_length_histogram"], {"1": 138, "2": 180, "3": 24})

    def test_mode_enumeration_cap_returns_unknown(self):
        result = enumerate_safe_modes(self.model, candidate_cap=10)
        self.assertEqual(result["search_status"], "UNKNOWN_MODE_ENUMERATION")
        self.assertIsNone(result["unsafe_rectangle_count"])
        self.assertEqual(result["checked_candidate_count"], 0)

    def test_pair_cap_returns_unknown_without_partial_success_claim(self):
        report = verify_mode_lattice(self.model, self.fixture, pair_cap=100)
        self.assertEqual(report["search_status"], "UNKNOWN_PAIR_ENUMERATION")
        self.assertEqual(report["checked_pair_count"], 0)
        self.assertIsNone(report["disconnected_pair_count"])

    def test_stale_model_digest_fails_closed(self):
        changed = copy.deepcopy(self.fixture)
        changed["model_binding"]["model_sha256"] = "0" * 64
        with self.assertRaisesRegex(ModeLatticeError, "model_binding_digest_mismatch"):
            verify_mode_lattice(self.model, changed)

    def test_duplicate_or_empty_local_action_sets_rejected(self):
        with self.assertRaisesRegex(ModeLatticeError, "empty_local_action_set"):
            self.oracle.check({"A": (), "B": ("hold",), "C": ("hold",)})
        with self.assertRaisesRegex(ModeLatticeError, "duplicate_local_action"):
            self.oracle.check({"A": ("hold", "hold"), "B": ("hold",), "C": ("hold",)})

    def test_unknown_action_rejected(self):
        with self.assertRaisesRegex(ModeLatticeError, "unsupported_local_action"):
            self.oracle.check({"A": ("teleport",), "B": ("hold",), "C": ("hold",)})


if __name__ == "__main__":
    unittest.main()
