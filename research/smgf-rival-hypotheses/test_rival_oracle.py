import json
import unittest
from pathlib import Path

from rival_oracle import evaluate, score_case, swap_target_rival_roles

DATA = json.loads(Path(__file__).with_name("cases_v0_1.json").read_text())


class RivalOracleTests(unittest.TestCase):
    def case(self, case_id):
        return next(c for c in DATA["cases"] if c["id"] == case_id)

    def test_background_is_explicit_candidate_and_rejected(self):
        result = score_case(self.case("background_only_rejection"))
        self.assertEqual(result["decision"], "background")
        self.assertEqual(result["winner"], "background")

    def test_ambiguous_case_abstains(self):
        result = score_case(self.case("ambiguous_target_rival"))
        self.assertEqual(result["decision"], "abstain")

    def test_no_eligible_evidence_abstains_even_with_high_invalid_support(self):
        result = score_case(self.case("no_eligible_observation_abstains"))
        self.assertEqual(result["decision"], "abstain")
        self.assertEqual(result["independent_group_count"], 0)

    def test_duplicate_views_contribute_one_acquisition_group(self):
        case = self.case("duplicate_views_count_once")
        full = score_case(case, use_lineage=True)
        naive = score_case(case, use_lineage=False)
        self.assertEqual(full["independent_group_count"], 1)
        self.assertAlmostEqual(full["candidate_scores"]["event_a"], 0.6)
        self.assertAlmostEqual(naive["candidate_scores"]["event_a"], 1.8)

    def test_independent_acquisitions_accumulate(self):
        result = score_case(self.case("independent_roots_accumulate"))
        self.assertEqual(result["independent_group_count"], 2)
        self.assertAlmostEqual(result["candidate_scores"]["event_a"], 0.9)

    def test_candidate_pool_decoys_do_not_displace_supported_event(self):
        result = score_case(self.case("candidate_pool_expansion"))
        self.assertEqual(result["decision"], "event_a")
        self.assertEqual(len(result["candidate_scores"]), 15)

    def test_rival_can_beat_initially_plausible_target(self):
        result = score_case(self.case("strong_alternative_wins"))
        self.assertEqual(result["decision"], "event_b")
        self.assertLess(result["target_rival_tau"], 0.0)

    def test_role_swap_intervention_reverses_pairwise_tau(self):
        case = self.case("target_a_beats_rival")
        original = score_case(case)
        swapped = score_case(swap_target_rival_roles(case, "event_a", "event_b"))
        self.assertGreater(original["candidate_scores"]["event_a"], original["candidate_scores"]["event_b"])
        self.assertLess(swapped["candidate_scores"]["event_a"], swapped["candidate_scores"]["event_b"])
        self.assertAlmostEqual(original["target_rival_tau"], -swapped["target_rival_tau"])
        self.assertAlmostEqual(original["candidate_scores"]["event_a"]-original["candidate_scores"]["event_b"], -1*(swapped["candidate_scores"]["event_a"]-swapped["candidate_scores"]["event_b"]))

    def test_pool_expansion_preserves_pairwise_target_rival_contrast(self):
        expanded = self.case("candidate_pool_expansion")
        compact = json.loads(json.dumps(expanded))
        compact["candidates"] = [c for c in compact["candidates"] if not c["id"].startswith("decoy_")]
        full_result = score_case(expanded)
        compact_result = score_case(compact)
        self.assertEqual(full_result["decision"], compact_result["decision"])
        self.assertAlmostEqual(full_result["target_rival_tau"], compact_result["target_rival_tau"])

    def test_within_root_conflict_is_not_mistaken_for_two_independent_votes(self):
        case = self.case("within_root_conflict_abstains")
        result = score_case(case)
        naive = score_case(case, use_lineage=False)
        self.assertEqual(result["independent_group_count"], 1)
        self.assertEqual(result["decision"], "abstain")
        self.assertEqual(naive["independent_group_count"], 2)

    def test_independent_rival_overrides_duplicate_target_views(self):
        result = score_case(self.case("independent_rival_overrides_duplicate_target"))
        self.assertEqual(result["decision"], "event_b")

    def test_evaluator_reports_background_false_foreground_separately(self):
        report = evaluate(DATA)
        self.assertEqual(report["case_count"], 12)
        self.assertEqual(report["false_foreground_rate_on_background"], 0.0)

    def test_candidate_ids_and_background_contract_are_enforced(self):
        case = json.loads(json.dumps(self.case("target_a_beats_rival")))
        case["candidates"].append(dict(case["candidates"][0]))
        with self.assertRaises(ValueError):
            score_case(case)


if __name__ == "__main__":
    unittest.main()
