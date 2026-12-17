import copy
import unittest
from audit import assess_claim, audit_campaign


def packet():
    budget = {"sols": 24, "robot_hours": 40, "energy_kwh": 120, "sample_mass_kg": 8}
    ids = ["fixed_grid", "posterior_mean", "maximum_uncertainty", "expected_information_gain", "decision_value", "seeded_random"]
    arms = [{"policy_id": x, "deployable": True, "budget": dict(budget), "observation_access": "policy_view"} for x in ids]
    arms.append({"policy_id": "perfect_information_oracle", "deployable": False, "budget": dict(budget), "observation_access": "hidden_evaluator"})
    def action(aid, preserve="clear", enabled=True):
        return {"action_id": aid, "enabled": enabled, "preserve_status": preserve, "depth_interval_m": [1, 5],
                "cost": {"sols": 2, "robot_hours": 3, "energy_kwh": 4, "sample_mass_kg": 1}}
    return {"scenario_id": "SYN-001", "evidence_class": "synthetic_fixture", "campaign_budget": budget,
            "policy_arms": arms, "candidate_actions": [action("scan-1"), action("sample-1"), action("blocked-1", "unknown", False)],
            "policy_view": {"prior_ref": "synthetic-prior", "lookahead": 0, "observations": []},
            "hidden_evaluator": {"not_for_policy": True, "truth": {"ice": False}},
            "source_register": [{"source_id": "USGS-2026"}, {"source_id": "NASA-ISRU"}]}


def evidence_chain():
    kinds = ["orbital_remote_observation", "calibrated_in_situ_sample", "spatial_model_validation", "access_test",
             "extraction_test", "mass_energy_balance", "independent_product_assay", "product_specification",
             "consumer_delivery_measurement", "consumer_acceptance"]
    out = []
    for i, kind in enumerate(kinds):
        item = {"evidence_id": f"ev-{i}", "kind": kind, "origin": "synthetic_fixture", "scope_id": "tile-1",
                "depth_interval_m": [1, 5], "independent": True, "result": "support", "measurement_ref": f"m-{i}"}
        if kind in {"calibrated_in_situ_sample", "independent_product_assay", "consumer_delivery_measurement"}:
            item["calibration_ref"] = f"cal-{i}"
        out.append(item)
    return out


def claim(stage, evidence):
    return {"claimed_stage": stage, "scope_id": "tile-1", "depth_interval_m": [1, 5], "evidence": evidence}


class CampaignAuditTests(unittest.TestCase):
    def test_valid_packet(self): self.assertEqual(audit_campaign(packet()), [])
    def test_policy_budgets_must_match(self):
        p = packet(); p["policy_arms"][0]["budget"]["energy_kwh"] += 1
        self.assertIn("POLICY_BUDGET_MISMATCH:fixed_grid", audit_campaign(p))
    def test_missing_baseline_blocks(self):
        p = packet(); p["policy_arms"] = p["policy_arms"][1:]
        self.assertTrue(any(x.startswith("DEPLOYABLE_BASELINE_MISSING") for x in audit_campaign(p)))
    def test_hidden_truth_leak_rejected(self):
        p = packet(); p["policy_view"]["debug"] = {"ground_truth": True}
        self.assertIn("HIDDEN_TRUTH_LEAK", audit_campaign(p))
    def test_oracle_must_not_be_deployable(self):
        p = packet(); p["policy_arms"][-1]["deployable"] = True
        self.assertIn("DEPLOYABLE_POLICY_ACCESS_INVALID:perfect_information_oracle", audit_campaign(p))
    def test_enabled_action_requires_clear_preserve_status(self):
        p = packet(); p["candidate_actions"][2]["enabled"] = True
        self.assertIn("ACTION_NOT_PRESERVE_CLEARED:blocked-1", audit_campaign(p))
    def test_disabled_unknown_preserve_action_is_ok(self):
        self.assertEqual(audit_campaign(packet()), [])
    def test_missing_cost_is_rejected(self):
        p = packet(); del p["candidate_actions"][0]["cost"]["sample_mass_kg"]
        self.assertIn("ACTION_COST_INVALID:scan-1", audit_campaign(p))
    def test_negative_cost_is_rejected(self):
        p = packet(); p["candidate_actions"][0]["cost"]["energy_kwh"] = -1
        self.assertIn("ACTION_COST_INVALID:scan-1", audit_campaign(p))
    def test_action_cannot_exceed_budget(self):
        p = packet(); p["candidate_actions"][0]["cost"]["sols"] = 25
        self.assertIn("ACTION_EXCEEDS_CAMPAIGN_BUDGET:scan-1", audit_campaign(p))
    def test_duplicate_action_id_rejected(self):
        p = packet(); p["candidate_actions"].append(copy.deepcopy(p["candidate_actions"][0]))
        self.assertIn("ACTION_ID_DUPLICATE:scan-1", audit_campaign(p))
    def test_bad_depth_interval_rejected(self):
        p = packet(); p["candidate_actions"][0]["depth_interval_m"] = [5, 1]
        self.assertIn("ACTION_DEPTH_INTERVAL_INVALID:scan-1", audit_campaign(p))
    def test_unknown_campaign_cost_blocks(self):
        p = packet(); p["campaign_budget"]["energy_kwh"] = None
        self.assertIn("CAMPAIGN_BUDGET_INVALID", audit_campaign(p))
    def test_duplicate_source_id_rejected(self):
        p = packet(); p["source_register"].append(dict(p["source_register"][0]))
        self.assertIn("SOURCE_ID_DUPLICATE", audit_campaign(p))
    def test_real_world_evidence_cannot_be_claimed_from_synthetic_packet(self):
        p = packet(); p["evidence_class"] = "physical_mars"
        self.assertIn("EVIDENCE_CLASS_NOT_SYNTHETIC", audit_campaign(p))


class EvidenceLadderTests(unittest.TestCase):
    def test_orbital_only_supports_remote_indication(self):
        ev = evidence_chain()[:1]
        self.assertEqual(assess_claim(claim("remote_indication", ev))["status"], "PASS")
        result = assess_claim(claim("extraction_demonstrated", ev))
        self.assertEqual(result["status"], "DEFER")
    def test_complete_synthetic_chain_passes_only_as_contract(self):
        result = assess_claim(claim("delivered_service", evidence_chain()))
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["reasons"], ["SYNTHETIC_CONTRACT_CONFORMANCE_ONLY"])
    def test_missing_sample_defers(self):
        ev = [x for x in evidence_chain() if x["kind"] != "calibrated_in_situ_sample"]
        self.assertEqual(assess_claim(claim("in_situ_characterization", ev))["status"], "DEFER")
    def test_scope_mismatch_defers(self):
        ev = evidence_chain(); ev[1]["scope_id"] = "adjacent-tile"
        self.assertEqual(assess_claim(claim("in_situ_characterization", ev))["status"], "DEFER")
    def test_depth_mismatch_defers(self):
        ev = evidence_chain(); ev[1]["depth_interval_m"] = [0, 1]
        self.assertEqual(assess_claim(claim("in_situ_characterization", ev))["status"], "DEFER")
    def test_non_independent_sample_defers(self):
        ev = evidence_chain(); ev[1]["independent"] = False
        self.assertEqual(assess_claim(claim("in_situ_characterization", ev))["status"], "DEFER")
    def test_missing_calibration_defers(self):
        ev = evidence_chain(); del ev[1]["calibration_ref"]
        self.assertEqual(assess_claim(claim("in_situ_characterization", ev))["status"], "DEFER")
    def test_model_inference_cannot_replace_measurement(self):
        ev = evidence_chain(); ev[1]["origin"] = "model_inference"
        self.assertEqual(assess_claim(claim("in_situ_characterization", ev))["status"], "DEFER")
    def test_contradiction_fails_claim(self):
        ev = evidence_chain(); ev[1]["result"] = "contradict"
        self.assertEqual(assess_claim(claim("in_situ_characterization", ev))["status"], "FAIL")
    def test_missing_product_assay_defers(self):
        ev = [x for x in evidence_chain() if x["kind"] != "independent_product_assay"]
        self.assertEqual(assess_claim(claim("qualified_product", ev))["status"], "DEFER")
    def test_missing_consumer_acceptance_defers(self):
        ev = [x for x in evidence_chain() if x["kind"] != "consumer_acceptance"]
        self.assertEqual(assess_claim(claim("delivered_service", ev))["status"], "DEFER")
    def test_duplicate_evidence_id_defers(self):
        ev = evidence_chain(); ev[1]["evidence_id"] = ev[0]["evidence_id"]
        self.assertEqual(assess_claim(claim("in_situ_characterization", ev))["status"], "DEFER")
    def test_unknown_claim_stage_defers(self):
        self.assertEqual(assess_claim({"claimed_stage": "recoverable_reserve", "evidence": []})["status"], "DEFER")
    def test_missing_mass_balance_defers_extraction(self):
        ev = [x for x in evidence_chain() if x["kind"] != "mass_energy_balance"]
        self.assertEqual(assess_claim(claim("extraction_demonstrated", ev))["status"], "DEFER")
    def test_missing_measurement_reference_defers(self):
        ev = evidence_chain(); del ev[1]["measurement_ref"]
        self.assertEqual(assess_claim(claim("in_situ_characterization", ev))["status"], "DEFER")
    def test_inconclusive_evidence_defers(self):
        ev = evidence_chain(); ev[1]["result"] = "inconclusive"
        self.assertEqual(assess_claim(claim("in_situ_characterization", ev))["status"], "DEFER")


if __name__ == "__main__":
    unittest.main()
