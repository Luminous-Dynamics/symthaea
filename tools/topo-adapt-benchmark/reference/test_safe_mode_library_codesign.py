from __future__ import annotations

import copy
import itertools
import unittest

from verify_three_agent_kcrv import canonical_digest
from verify_safe_mode_library_codesign import (
    LibraryCodesignError,
    verify_mode_library_codesign,
)


AGENTS = ["A", "B", "C"]


def synthetic_model():
    actions = {agent: ["hold", "repair"] for agent in AGENTS}
    worlds = [{
        "id": "w0",
        "observations": {agent: "o0" for agent in AGENTS},
    }]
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
        "description": "Synthetic one-world cover-co-design test fixture.",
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


def synthetic_fixture(model):
    return {
        "schema_version": "topo_adapt_mode_library_codesign_v0_1",
        "model_binding": {
            "schema_version": model["schema_version"],
            "model_sha256": canonical_digest(model),
        },
        "limits": {
            "max_rectangle_candidates": 10000,
            "max_optimal_covers": 10000,
        },
        "expected": {
            "candidate_rectangle_count": 27,
            "safe_joint_action_count": 7,
            "safe_rectangle_count": 19,
            "minimum_cover_size": 3,
            "optimal_cover_count": 25,
            "connected_optimal_cover_count": 7,
            "disconnected_optimal_cover_count": 18,
            "component_count_histogram": {"1": 7, "2": 12, "3": 6},
            "direct_edge_count_histogram": {"0": 6, "1": 12, "2": 6, "3": 1},
            "connected_diameter_histogram": {"1": 1, "2": 6},
            "best_cover_mode_count": 3,
            "best_cover_undirected_edge_count": 3,
            "best_cover_diameter": 1,
            "best_cover_directed_pair_count": 6,
            "best_cover_route_edge_histogram": {"1": 6},
            "best_cover_total_projection_installs": 12,
            "best_cover_max_projection_installs_per_route": 2,
            "best_cover_all_partial_states_safe": True,
        },
    }


class SafeModeLibraryCodesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = synthetic_model()
        cls.fixture = synthetic_fixture(cls.model)
        cls.report = verify_mode_library_codesign(cls.model, cls.fixture)

    def test_minimum_cover_enumeration(self):
        report = self.report
        self.assertEqual(report["search_status"], "COMPLETE")
        self.assertEqual(report["candidate_rectangle_count"], 27)
        self.assertEqual(report["safe_joint_action_count"], 7)
        self.assertEqual(report["safe_rectangle_count"], 19)
        self.assertEqual(report["minimum_cover_size"], 3)
        self.assertEqual(report["optimal_cover_count"], 25)

    def test_minimum_covers_are_not_all_bridge_connected(self):
        self.assertEqual(self.report["connected_optimal_cover_count"], 7)
        self.assertEqual(self.report["disconnected_optimal_cover_count"], 18)
        self.assertEqual(
            self.report["component_count_histogram"],
            {"1": 7, "2": 12, "3": 6},
        )

    def test_cover_bridge_edge_histogram(self):
        self.assertEqual(
            self.report["direct_edge_count_histogram"],
            {"0": 6, "1": 12, "2": 6, "3": 1},
        )
        self.assertEqual(
            self.report["connected_diameter_histogram"],
            {"1": 1, "2": 6},
        )

    def test_selected_library_is_three_single_anchor_modes(self):
        selected = self.report["selected_library"]
        self.assertEqual(selected["mode_count"], 3)
        self.assertEqual(selected["component_count"], 1)
        self.assertEqual(selected["undirected_edge_count"], 3)
        self.assertEqual(selected["maximum_shortest_path_edges"], 1)
        self.assertEqual(selected["reachable_pair_count"], 6)
        self.assertEqual(selected["route_hop_histogram"], {"1": 6})
        self.assertEqual(selected["total_directed_pair_projection_installs"], 12)
        self.assertEqual(selected["maximum_pair_projection_installs"], 2)
        self.assertTrue(selected["all_partial_states_safe"])
        self.assertEqual(self.report["best_cover_anchor_agents"], ["A", "B", "C"])

        anchor_agents = set()
        for mode in selected["modes"]:
            restricted = [
                agent for agent in AGENTS
                if mode["action_sets"][agent] == ["hold"]
            ]
            self.assertEqual(len(restricted), 1)
            anchor_agents.update(restricted)
        self.assertEqual(anchor_agents, set(AGENTS))

    def test_selected_library_contains_auditable_edge_receipts(self):
        selected = self.report["selected_library"]
        self.assertEqual(len(selected["pair_routes"]), 6)
        for route in selected["pair_routes"]:
            self.assertEqual(route["hop_count"], 1)
            self.assertEqual(route["projection_install_count"], 2)
            self.assertEqual(len(route["edge_receipts"]), 1)
            self.assertTrue(route["edge_receipts"][0]["all_partial_states_safe"])

    def test_rectangle_cap_returns_unknown(self):
        report = verify_mode_library_codesign(
            self.model, self.fixture, candidate_cap=10
        )
        self.assertEqual(report["search_status"], "UNKNOWN_MINIMUM_COVER")
        self.assertIsNone(report["minimum_cover_size"])
        self.assertIsNone(report["selected_library"])

    def test_cover_cap_returns_unknown(self):
        report = verify_mode_library_codesign(
            self.model, self.fixture, optimal_cover_cap=10
        )
        self.assertEqual(report["search_status"], "UNKNOWN_OPTIMAL_COVER_ENUMERATION")
        self.assertIsNone(report["optimal_cover_count"])
        self.assertEqual(report["minimum_cover_size"], 3)
        self.assertIsNone(report["selected_library"])

    def test_stale_model_digest_fails_closed(self):
        changed = copy.deepcopy(self.fixture)
        changed["model_binding"]["model_sha256"] = "0" * 64
        with self.assertRaisesRegex(
            LibraryCodesignError, "model_binding_digest_mismatch"
        ):
            verify_mode_library_codesign(self.model, changed)

    def test_unknown_schema_fails_closed(self):
        changed = copy.deepcopy(self.fixture)
        changed["schema_version"] = "unknown"
        with self.assertRaisesRegex(
            LibraryCodesignError, "unsupported_library_codesign_schema"
        ):
            verify_mode_library_codesign(self.model, changed)


if __name__ == "__main__":
    unittest.main(verbosity=2)
