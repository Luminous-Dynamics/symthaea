from __future__ import annotations

import copy
import itertools
import unittest

from verify_three_agent_kcrv import canonical_digest
from verify_selected_library_reconfiguration import (
    SelectedLibraryMigrationError,
    verify_selected_library_migration,
)

AGENTS = ["A", "B", "C"]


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
        "description": "Synthetic one-world selected-library protocol test model.",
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


def library_fixture(model):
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
            "best_cover_anchor_agents": ["A", "B", "C"],
        },
    }


def lattice_fixture(model):
    # The protocol verifier independently re-runs the full mode lattice.
    # Empty expected means this test checks the full procedure without pinning
    # actual-fixture-only receipt digests in a synthetic unit test.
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
        "expected": {},
    }


def protocol_fixture(model):
    return {
        "schema_version": "topo_adapt_selected_library_reconfiguration_v0_1",
        "model_binding": {
            "schema_version": model["schema_version"],
            "model_sha256": canonical_digest(model),
        },
        "protocol": {"epoch": 1, "max_events_per_transaction": 1000},
        "expected": {
            "safe_joint_action_count": 7,
            "selected_mode_count": 3,
            "selected_library_undirected_edge_count": 3,
            "selected_library_directed_mode_pairs": 6,
            "selected_library_route_hop_histogram": {"1": 6},
            "selected_library_total_projection_installs": 12,
            "selected_library_total_acknowledgements": 24,
            "selected_library_control_messages": 36,
            "maximum_events_per_route": 8,
            "event_prefixes_checked": 48,
            "unsafe_prefixes": 0,
            "ack_loss_trials": 24,
            "ack_loss_recovered": 24,
            "restart_trials": 108,
            "restart_recovered": 108,
            "full_lattice_mode_count": 19,
            "full_lattice_directed_mode_pairs": 342,
            "full_lattice_total_projection_installs": 1076,
            "selected_library_install_reduction_percent": 98.88475836431227,
            "naive_agent_order_schedule_count": 36,
            "naive_agent_order_safe_schedule_count": 18,
            "naive_agent_order_unsafe_schedule_count": 18,
            "naive_pairs_with_unsafe_order": 6,
            "naive_unsafe_order_histogram_by_pair": {"3": 6},
            "full_lattice_average_installs_per_route": 1076 / 342,
            "selected_library_average_installs_per_route": 2,
            "per_route_install_reduction_percent": 36.431226765799266,
        },
    }


class SelectedLibraryReconfigurationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = synthetic_model()
        cls.library = library_fixture(cls.model)
        cls.lattice = lattice_fixture(cls.model)
        cls.protocol = protocol_fixture(cls.model)
        cls.report = verify_selected_library_migration(
            cls.model, cls.library, cls.lattice, cls.protocol
        )

    def test_selected_library_completes_every_directed_pair(self):
        self.assertEqual(self.report["completed_transactions"], 6)
        self.assertEqual(self.report["selected_mode_count"], 3)
        self.assertEqual(self.report["selected_library_directed_mode_pairs"], 6)
        self.assertEqual(self.report["selected_library_route_hop_histogram"], {"1": 6})

    def test_selected_library_preserves_all_safe_joint_action_coverage(self):
        self.assertEqual(self.report["safe_joint_action_count"], 7)
        self.assertEqual(self.report["covered_safe_joint_action_count"], 7)

    def test_projection_and_ack_costs_match_single_anchor_routes(self):
        self.assertEqual(self.report["selected_library_total_projection_installs"], 12)
        self.assertEqual(self.report["selected_library_total_acknowledgements"], 24)
        self.assertEqual(self.report["selected_library_control_messages"], 36)
        self.assertEqual(self.report["maximum_events_per_route"], 8)

    def test_every_selected_route_event_prefix_is_safe(self):
        self.assertEqual(self.report["event_prefixes_checked"], 48)
        self.assertEqual(self.report["unsafe_prefixes"], 0)

    def test_ack_loss_recovery_for_every_expected_ack(self):
        self.assertEqual(self.report["ack_loss_trials"], 24)
        self.assertEqual(self.report["ack_loss_recovered"], 24)

    def test_restart_recovery_at_every_nonterminal_prefix_and_participant(self):
        self.assertEqual(self.report["restart_trials"], 108)
        self.assertEqual(self.report["restart_recovered"], 108)

    def test_naive_direct_rollout_is_not_order_robust(self):
        self.assertEqual(self.report["naive_agent_order_schedule_count"], 36)
        self.assertEqual(self.report["naive_agent_order_unsafe_schedule_count"], 18)
        self.assertEqual(self.report["naive_agent_order_safe_schedule_count"], 18)
        self.assertEqual(self.report["naive_pairs_with_unsafe_order"], 6)

    def test_selected_library_reduces_installs_vs_full_lattice(self):
        self.assertEqual(self.report["full_lattice_mode_count"], 19)
        self.assertEqual(self.report["full_lattice_directed_mode_pairs"], 342)
        self.assertEqual(self.report["full_lattice_total_projection_installs"], 1076)
        self.assertAlmostEqual(
            self.report["selected_library_install_reduction_percent"],
            98.88475836431227,
            places=9,
        )

    def test_model_binding_mismatch_fails_closed(self):
        changed = copy.deepcopy(self.protocol)
        changed["model_binding"]["model_sha256"] = "0" * 64
        with self.assertRaisesRegex(
            SelectedLibraryMigrationError, "protocol_model_digest_mismatch"
        ):
            verify_selected_library_migration(
                self.model, self.library, self.lattice, changed
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
