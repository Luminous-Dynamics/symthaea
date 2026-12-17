import copy
import json
import unittest
from pathlib import Path

from audit import audit_manifest

FIXTURE = Path(__file__).with_name("mars_worksite_manifest_v0_1.json")


class MarsWorksiteAuditTests(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads(FIXTURE.read_text(encoding="utf-8"))

    def assertFinding(self, manifest, expected):
        findings = audit_manifest(manifest)
        self.assertIn(expected, findings, findings)

    def test_frozen_synthetic_manifest_is_structurally_conformant(self):
        self.assertEqual(audit_manifest(self.manifest), [])

    def test_held_out_scenario_cannot_be_used_for_tuning(self):
        broken = copy.deepcopy(self.manifest)
        broken["scenario"]["evaluation_split"] = "held_out_test"
        broken["scenario"]["policy_tuned_on_scenario"] = True
        self.assertFinding(broken, "held_out_scenario_used_for_tuning")

    def test_independent_unit_lineage_is_required(self):
        broken = copy.deepcopy(self.manifest)
        broken["scenario"]["independent_unit_id"] = ""
        self.assertFinding(broken, "independent_unit_id_missing")

    def test_physical_actuation_cannot_be_enabled_by_this_manifest(self):
        broken = copy.deepcopy(self.manifest)
        broken["execution_boundary"]["physical_actuation_enabled"] = True
        self.assertFinding(broken, "physical_authority_boundary_not_fail_closed")

    def test_unknown_platform_cannot_receive_a_task(self):
        broken = copy.deepcopy(self.manifest)
        broken["tasks"][0]["assigned_platform_id"] = "unregistered-robot"
        self.assertFinding(broken, "task_platform_missing:survey-worksite")

    def test_tool_must_belong_to_assigned_host(self):
        broken = copy.deepcopy(self.manifest)
        broken["tasks"][0]["tool_profile_id"] = "metrology-probe"
        self.assertFinding(broken, "task_tool_host_mismatch:survey-worksite")

    def test_task_capability_must_exist_on_platform(self):
        broken = copy.deepcopy(self.manifest)
        broken["tasks"][0]["required_capability_profile_id"] = "structural-drilling"
        self.assertFinding(broken, "task_capability_not_on_platform:survey-worksite")

    def test_missing_dependency_is_rejected(self):
        broken = copy.deepcopy(self.manifest)
        broken["tasks"][1]["depends_on_all"] = ["absent-task"]
        self.assertFinding(broken, "task_dependency_missing:move-calibration-payload:absent-task")

    def test_dependency_cycle_is_rejected(self):
        broken = copy.deepcopy(self.manifest)
        broken["tasks"][0]["depends_on_all"] = ["inspect-nonstructural-module"]
        self.assertTrue(any(x.startswith("task_dependency_cycle:") for x in audit_manifest(broken)))

    def test_unknown_resource_cannot_be_reserved(self):
        broken = copy.deepcopy(self.manifest)
        broken["tasks"][0]["resource_claims"][0]["resource_id"] = "unregistered-power"
        self.assertFinding(broken, "task_resource_missing:survey-worksite")

    def test_duplicate_event_sequence_is_rejected(self):
        broken = copy.deepcopy(self.manifest)
        broken["events"][1]["sequence"] = broken["events"][0]["sequence"]
        self.assertTrue(any(x.startswith("event_sequence_duplicate:") for x in audit_manifest(broken)))

    def test_robot_claim_is_not_accepted_output(self):
        broken = copy.deepcopy(self.manifest)
        broken["tasks"][0]["execution_status"] = "robot_claimed_complete"
        broken["tasks"][0]["accepted_output_ref"] = "unverified-output"
        broken["tasks"][0]["acceptance_evidence_ref"] = "robot-says-done"
        self.assertFinding(broken, "robot_claim_promoted_without_independent_acceptance:survey-worksite")

    def test_accepted_task_requires_qualified_capability(self):
        broken = copy.deepcopy(self.manifest)
        task = broken["tasks"][0]
        task["execution_status"] = "independently_accepted"
        task["accepted_output_ref"] = "output-001"
        task["acceptance_evidence_ref"] = "acceptance-001"
        self.assertFinding(broken, "accepted_task_capability_not_qualified:survey-worksite")

    def test_evaluator_truth_is_not_in_controller_observation(self):
        broken = copy.deepcopy(self.manifest)
        broken["controller_visible_observations"][0]["evaluator_truth_ref"] = "oracle-survey-01"
        self.assertTrue(any("observation" in x for x in audit_manifest(broken)))

    def test_fault_target_must_be_declared(self):
        broken = copy.deepcopy(self.manifest)
        broken["fault_schedule"][0]["target_id"] = "unknown-robot"
        self.assertFinding(broken, "fault_target_missing:unknown-robot")

    def test_deterministic_permutation_of_commutative_records(self):
        first = audit_manifest(self.manifest)
        second = copy.deepcopy(self.manifest)
        second["platforms"].reverse()
        second["tasks"].reverse()
        second["events"].reverse()
        second["infrastructure"].reverse()
        self.assertEqual(first, audit_manifest(second))


if __name__ == "__main__":
    unittest.main(verbosity=2)
