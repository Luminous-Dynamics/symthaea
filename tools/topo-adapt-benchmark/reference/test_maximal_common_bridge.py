from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from verify_maximal_common_bridge import verify_maximal_common_bridge
from verify_temporal_contract_switching import ContractSwitchError

ROOT = Path(__file__).resolve().parents[1]
MODEL = json.loads((ROOT / "fixtures" / "temporal_contract_switching_v0_1.json").read_text())["model"]
FIXTURE = json.loads((ROOT / "fixtures" / "maximal_common_bridge_v0_1.json").read_text())


class MaximalCommonBridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = verify_maximal_common_bridge(MODEL, FIXTURE)

    def test_all_paired_contract_states_have_safe_common_profiles(self):
        self.assertEqual(self.result["paired_contract_state_cases"], 36)
        self.assertEqual(self.result["common_profiles_safe_under_both"], 36)
        self.assertEqual(self.result["unsafe_common_profiles"], 0)

    def test_intersection_is_greatest_common_local_profile(self):
        self.assertEqual(self.result["current_quiescent_bridge_is_subset_cases"], 36)
        self.assertEqual(self.result["quiescent_bridge_total_action_permissions"], 108)
        self.assertEqual(self.result["maximal_common_bridge_total_action_permissions"], 126)
        self.assertEqual(self.result["additional_action_permissions"], 18)

    def test_active_resource_can_drain_without_violating_either_contract(self):
        self.assertEqual(self.result["additional_active_exit_cases"], 18)
        self.assertEqual(self.result["safe_drain_exit_successors"], 18)
        self.assertEqual(self.result["aligned_free_successors_with_one_entry"], 18)

    def test_reachable_bridge_graph_is_exhaustively_safe(self):
        self.assertEqual(self.result["reachable_paired_automaton_states"], 54)
        self.assertEqual(self.result["common_joint_action_profiles_checked"], 90)
        self.assertEqual(self.result["safe_common_joint_action_profiles"], 90)
        self.assertEqual(self.result["common_bridge_state_transition_edges"], 90)

    def test_priority_conflicts_block_entry_until_states_align(self):
        self.assertEqual(self.result["misaligned_idle_state_pairs"], 18)
        self.assertEqual(self.result["common_bridge_enter_enabled_cases"], 0)
        self.assertEqual(self.result["aligned_idle_state_pairs"], 18)
        self.assertEqual(self.result["common_bridge_new_entry_edges"], 18)

    def test_bad_model_digest_fails_closed(self):
        bad = copy.deepcopy(FIXTURE)
        bad["model_binding"]["model_sha256"] = "0" * 64
        with self.assertRaisesRegex(ContractSwitchError, "model_digest_mismatch"):
            verify_maximal_common_bridge(MODEL, bad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
