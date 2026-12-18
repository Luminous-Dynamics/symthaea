"""Adversarial tests for fail-closed EPANET proposal preflight."""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from validate_epanet_proposal import ProposalRejected, validate_proposal

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "fixtures" / "epanet_model_binding_preflight_v0_1.json"
PROPOSAL_PATH = ROOT / "fixtures" / "epanet_simulation_proposal_preflight_v0_1.json"


class EpanetProposalPreflightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
        cls.proposal = json.loads(PROPOSAL_PATH.read_text(encoding="utf-8"))

    def test_valid_proposal_returns_only_structural_preflight_receipt(self) -> None:
        receipt = validate_proposal(self.model, self.proposal)
        self.assertEqual(receipt["preflight_status"], "STRUCTURALLY_VALID")
        self.assertEqual(receipt["execution_status"], "NOT_EXECUTED")
        self.assertFalse(receipt["physical_actuation_authorized"])
        self.assertFalse(receipt["hydraulic_safety_verified"])
        self.assertEqual(receipt["validated_operation_count"], 4)
        self.assertEqual(len(receipt["proposal_sha256"]), 64)

    def test_model_binding_digest_mismatch_is_rejected(self) -> None:
        proposal = copy.deepcopy(self.proposal)
        proposal["model_binding"]["inp_sha256"] = "0" * 64
        with self.assertRaisesRegex(ProposalRejected, "proposal_model_binding_mismatch"):
            validate_proposal(self.model, proposal)

    def test_model_engine_version_mismatch_is_rejected(self) -> None:
        proposal = copy.deepcopy(self.proposal)
        proposal["model_binding"]["epanet_engine"] = "2.3"
        with self.assertRaisesRegex(ProposalRejected, "proposal_model_binding_mismatch"):
            validate_proposal(self.model, proposal)

    def test_unit_system_mismatch_is_rejected(self) -> None:
        proposal = copy.deepcopy(self.proposal)
        proposal["model_binding"]["unit_system"] = "GPM"
        with self.assertRaisesRegex(ProposalRejected, "proposal_model_binding_mismatch"):
            validate_proposal(self.model, proposal)

    def test_wrong_pressure_head_unit_is_rejected(self) -> None:
        proposal = copy.deepcopy(self.proposal)
        proposal["operations"][3]["unit"] = "psi"
        with self.assertRaisesRegex(ProposalRejected, "pressure_head_unit_must_be_meters"):
            validate_proposal(self.model, proposal)

    def test_unknown_pump_identifier_is_rejected(self) -> None:
        proposal = copy.deepcopy(self.proposal)
        proposal["operations"][0]["target_id"] = "PUMP-NOT-IN-MODEL"
        with self.assertRaisesRegex(ProposalRejected, "target_not_in_pinned_model"):
            validate_proposal(self.model, proposal)

    def test_demand_multiplier_out_of_range_is_rejected(self) -> None:
        proposal = copy.deepcopy(self.proposal)
        proposal["operations"][2]["value"] = 9.0
        with self.assertRaisesRegex(ProposalRejected, "demand_multiplier_out_of_range"):
            validate_proposal(self.model, proposal)

    def test_pump_status_outside_enum_is_rejected(self) -> None:
        proposal = copy.deepcopy(self.proposal)
        proposal["operations"][0]["status"] = "MAYBE"
        with self.assertRaisesRegex(ProposalRejected, "operation_status_invalid"):
            validate_proposal(self.model, proposal)

    def test_operation_time_outside_simulation_is_rejected(self) -> None:
        proposal = copy.deepcopy(self.proposal)
        proposal["operations"][0]["effective_time_seconds"] = 3601
        with self.assertRaisesRegex(ProposalRejected, "operation_time_out_of_range"):
            validate_proposal(self.model, proposal)

    def test_operation_order_is_enforced(self) -> None:
        proposal = copy.deepcopy(self.proposal)
        proposal["operations"][0], proposal["operations"][1] = (
            proposal["operations"][1], proposal["operations"][0]
        )
        with self.assertRaisesRegex(ProposalRejected, "operation_time_out_of_order"):
            validate_proposal(self.model, proposal)

    def test_non_dividing_hydraulic_step_is_rejected(self) -> None:
        proposal = copy.deepcopy(self.proposal)
        proposal["simulation"]["hydraulic_step_seconds"] = 700
        with self.assertRaisesRegex(ProposalRejected, "hydraulic_step_does_not_divide_duration"):
            validate_proposal(self.model, proposal)

    def test_unapproved_scope_is_rejected(self) -> None:
        proposal = copy.deepcopy(self.proposal)
        proposal["scope"] = "field_actuation"
        with self.assertRaisesRegex(ProposalRejected, "scope_must_be_sandbox_simulation_only"):
            validate_proposal(self.model, proposal)

    def test_unknown_shell_or_instruction_field_is_rejected(self) -> None:
        proposal = copy.deepcopy(self.proposal)
        proposal["shell_command"] = "rm -rf /"
        with self.assertRaisesRegex(ProposalRejected, "proposal:unknown_keys"):
            validate_proposal(self.model, proposal)

    def test_operation_freeform_code_field_is_rejected(self) -> None:
        proposal = copy.deepcopy(self.proposal)
        proposal["operations"][0]["python_code"] = "open('/etc/passwd').read()"
        with self.assertRaisesRegex(ProposalRejected, "unknown_keys"):
            validate_proposal(self.model, proposal)

    def test_duplicate_operation_ids_are_rejected(self) -> None:
        proposal = copy.deepcopy(self.proposal)
        proposal["operations"][1]["operation_id"] = proposal["operations"][0]["operation_id"]
        with self.assertRaisesRegex(ProposalRejected, "duplicate_operation_id"):
            validate_proposal(self.model, proposal)

    def test_unknown_top_level_proposal_key_is_rejected(self) -> None:
        proposal = copy.deepcopy(self.proposal)
        proposal["actuation_endpoint"] = "scada://plant"
        with self.assertRaisesRegex(ProposalRejected, "proposal:unknown_keys"):
            validate_proposal(self.model, proposal)


if __name__ == "__main__":
    unittest.main()
