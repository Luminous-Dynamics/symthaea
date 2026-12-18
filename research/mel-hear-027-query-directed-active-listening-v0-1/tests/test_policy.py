from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import policy
from generate_fixtures import make_payload
from jsonschema import Draft202012Validator


class QueryDirectedPolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.payload = make_payload()
        self.by_id = {case["case_id"]: case for case in self.payload["cases"]}

    def test_committed_input_and_report_validate_against_draft_2020_12_schemas(self) -> None:
        fixtures = ROOT / "fixtures"
        schemas = ROOT / "schemas"
        input_schema = json.loads((schemas / "policy-input-v0.1.schema.json").read_text(encoding="utf-8"))
        report_schema = json.loads((schemas / "policy-report-v0.1.schema.json").read_text(encoding="utf-8"))
        report = policy.evaluate_input(self.payload)
        golden = json.loads((fixtures / "golden-assertions-v0.1.json").read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(input_schema)
        Draft202012Validator.check_schema(report_schema)
        Draft202012Validator(input_schema).validate(self.payload)
        Draft202012Validator(report_schema).validate(report)
        self.assertEqual(report["case_count"], golden["expected_case_count"])
        observed = {case["case_id"]: case for case in report["results"]}
        for case_id, expected in golden["cases"].items():
            self.assertEqual(observed[case_id]["policy_status"], expected["policy_status"])
            self.assertEqual(observed[case_id]["selected_action_id"], expected["selected_action_id"])
            if "generic_entropy_action_id" in expected:
                self.assertEqual(observed[case_id]["generic_entropy_action_id"], expected["generic_entropy_action_id"])
            for action_id, metrics in expected.get("actions", {}).items():
                action = next(a for a in observed[case_id]["candidates"] if a["action_id"] == action_id)
                for metric, value in metrics.items():
                    self.assertAlmostEqual(action[metric], value)

    def test_query_specific_evsi_beats_global_latent_entropy(self) -> None:
        result = policy.evaluate_case(copy.deepcopy(self.by_id["query-misalignment"]))
        self.assertEqual(result["policy_status"], "selected")
        self.assertEqual(result["selected_action_id"], "direct-pitch-probe")
        self.assertEqual(result["generic_entropy_action_id"], "separator-source-classification")
        candidates = {c["action_id"]: c for c in result["candidates"]}
        self.assertAlmostEqual(candidates["separator-source-classification"]["latent_entropy_reduction_bits"], 2.0)
        self.assertAlmostEqual(candidates["separator-source-classification"]["decision_evsi"], 0.0)
        self.assertAlmostEqual(candidates["direct-pitch-probe"]["latent_entropy_reduction_bits"], 1.0)
        self.assertAlmostEqual(candidates["direct-pitch-probe"]["decision_evsi"], 0.5)
        self.assertEqual(candidates["direct-pitch-probe"]["resolution_probability"], 1.0)

    def test_robust_policy_needs_no_prior_or_probabilities(self) -> None:
        case = copy.deepcopy(self.by_id["robust-query-misalignment"])
        self.assertEqual(case["prior_by_hypothesis"], {})
        self.assertIsNone(case["decision_loss_matrix"])
        result = policy.evaluate_case(case)
        self.assertEqual(result["selected_action_id"], "robust-direct-pitch-probe")
        candidates = {c["action_id"]: c for c in result["candidates"]}
        self.assertEqual(candidates["robust-source-separation"]["worst_case_ambiguity_reduction"], 0)
        self.assertEqual(candidates["robust-direct-pitch-probe"]["worst_case_ambiguity_reduction"], 1)

    def test_robust_action_must_cover_every_admissible_hypothesis(self) -> None:
        case = copy.deepcopy(self.by_id["robust-query-misalignment"])
        case["actions"][0]["outcomes"][-1]["compatible_hypothesis_ids"].remove("h8")
        action = case["actions"][0]
        action["outcome_model_sha256"] = policy.digest({
            "history_sha256": action["history_sha256"],
            "outcomes": action["outcomes"],
            "calibration": action["calibration"],
        })
        with self.assertRaisesRegex(ValueError, "does not cover every admissible hypothesis"):
            policy.evaluate_case(case)

    def test_robust_action_rejects_unknown_hypothesis_ids(self) -> None:
        case = copy.deepcopy(self.by_id["robust-query-misalignment"])
        case["actions"][0]["outcomes"][0]["compatible_hypothesis_ids"].append("not-admissible")
        action = case["actions"][0]
        action["outcome_model_sha256"] = policy.digest({
            "history_sha256": action["history_sha256"],
            "outcomes": action["outcomes"],
            "calibration": action["calibration"],
        })
        with self.assertRaisesRegex(ValueError, "refers outside current admissible set"):
            policy.evaluate_case(case)

    def test_action_audio_and_query_bindings_are_mandatory(self) -> None:
        case = copy.deepcopy(self.by_id["query-misalignment"])
        case["actions"][1]["query_id"] = "different-query"
        result = policy.evaluate_case(case)
        candidate = next(c for c in result["candidates"] if c["action_id"] == "direct-pitch-probe")
        self.assertFalse(candidate["eligible"])
        self.assertIn("query_mismatch", candidate["rejection_reasons"])

        case = copy.deepcopy(self.by_id["query-misalignment"])
        case["actions"][1]["input_audio_sha256"] = "0" * 64
        case["actions"][1]["outcome_model_sha256"] = policy.digest({
            "history_sha256": case["actions"][1]["history_sha256"],
            "outcomes": case["actions"][1]["outcomes"],
            "calibration": case["actions"][1]["calibration"],
        })
        result = policy.evaluate_case(case)
        candidate = next(c for c in result["candidates"] if c["action_id"] == "direct-pitch-probe")
        self.assertFalse(candidate["eligible"])
        self.assertIn("evidence_or_model_class_mismatch", candidate["rejection_reasons"])

    def test_duplicate_action_ids_rejected(self) -> None:
        case = copy.deepcopy(self.by_id["query-misalignment"])
        case["actions"][1]["action_id"] = case["actions"][0]["action_id"]
        with self.assertRaisesRegex(ValueError, "invalid or duplicate action_id"):
            policy.evaluate_case(case)

    def test_already_identified_query_spends_no_measurement_budget(self) -> None:
        result = policy.evaluate_case(copy.deepcopy(self.by_id["already-identified"]))
        self.assertEqual(result["policy_status"], "already_identified")
        self.assertIsNone(result["selected_action_id"])
        self.assertEqual(result["candidates"], [])

    def test_incomplete_candidate_singleton_is_not_identification(self) -> None:
        result = policy.evaluate_case(copy.deepcopy(self.by_id["incomplete-candidate-singleton"]))
        self.assertEqual(result["baseline_disposition"], "unresolved_in_candidate_set")
        self.assertEqual(result["policy_status"], "unresolved")
        self.assertIsNone(result["selected_action_id"])

    def test_budget_and_rights_fail_closed(self) -> None:
        result = policy.evaluate_case(copy.deepcopy(self.by_id["no-feasible-action"]))
        self.assertEqual(result["policy_status"], "no_action")
        candidates = {c["action_id"]: c for c in result["candidates"]}
        self.assertEqual(candidates["over-budget-pitch-probe"]["rejection_reasons"], ["over_budget"])
        self.assertEqual(candidates["rights-unknown-separation"]["rejection_reasons"], ["rights_not_cleared"])

    def test_history_conditional_calibration_must_match_exact_history(self) -> None:
        result = policy.evaluate_case(copy.deepcopy(self.by_id["history-mismatch"]))
        self.assertEqual(result["policy_status"], "no_action")
        self.assertIn("outcome_model_not_conditioned_on_exact_history", result["candidates"][0]["rejection_reasons"])

    def test_no_compatible_hypotheses_is_not_estimable(self) -> None:
        result = policy.evaluate_case(copy.deepcopy(self.by_id["not-estimable"]))
        self.assertEqual(result["baseline_disposition"], "not_estimable")
        self.assertEqual(result["policy_status"], "not_estimable")

    def test_outcome_table_mutation_breaks_canonical_digest(self) -> None:
        case = copy.deepcopy(self.by_id["query-misalignment"])
        action = case["actions"][0]
        action["outcomes"][0]["likelihood_by_hypothesis"]["h1"] = 0.9
        with self.assertRaisesRegex(ValueError, "outcome model digest"):
            policy.validate_action_shape(action, set())

    def test_likelihood_rows_must_normalize_per_hypothesis(self) -> None:
        case = copy.deepcopy(self.by_id["query-misalignment"])
        action = case["actions"][1]
        action["outcomes"][0]["likelihood_by_hypothesis"]["h1"] = 0.8
        action["outcome_model_sha256"] = policy.digest({
            "history_sha256": action["history_sha256"],
            "outcomes": action["outcomes"],
            "calibration": action["calibration"],
        })
        with self.assertRaisesRegex(ValueError, "do not sum to one"):
            policy.evaluate_case(case)

    def test_robust_mode_rejects_a_hidden_prior(self) -> None:
        case = copy.deepcopy(self.by_id["robust-query-misalignment"])
        case["prior_by_hypothesis"] = {f"h{i}": 0.125 for i in range(1, 9)}
        with self.assertRaisesRegex(ValueError, "must not supply a prior"):
            policy.evaluate_case(case)

    def test_calibrated_mode_rejects_zero_prior_for_an_admissible_explanation(self) -> None:
        case = copy.deepcopy(self.by_id["query-misalignment"])
        case["prior_by_hypothesis"]["h8"] = 0.0
        case["prior_by_hypothesis"]["h1"] = 0.25
        with self.assertRaisesRegex(ValueError, "strictly positive"):
            policy.evaluate_case(case)

    def test_calibrated_mode_requires_explicit_loss_matrix(self) -> None:
        case = copy.deepcopy(self.by_id["query-misalignment"])
        case["decision_loss_matrix"] = None
        with self.assertRaisesRegex(ValueError, "decision_loss_matrix"):
            policy.evaluate_case(case)

    def test_bad_loss_matrix_is_rejected(self) -> None:
        case = copy.deepcopy(self.by_id["query-misalignment"])
        case["decision_loss_matrix"]["rows"][0]["losses"][0]["loss"] = -1
        with self.assertRaisesRegex(ValueError, "finite non-negative"):
            policy.evaluate_case(case)

    def test_marginal_likelihood_model_is_not_eligible(self) -> None:
        case = copy.deepcopy(self.by_id["query-misalignment"])
        action = case["actions"][1]
        action["calibration"]["conditioning_mode"] = "marginal"
        action["outcome_model_sha256"] = policy.digest({
            "history_sha256": action["history_sha256"],
            "outcomes": action["outcomes"],
            "calibration": action["calibration"],
        })
        result = policy.evaluate_case(case)
        candidate = next(c for c in result["candidates"] if c["action_id"] == action["action_id"])
        self.assertFalse(candidate["eligible"])
        self.assertIn("outcome_model_not_conditioned_on_exact_history", candidate["rejection_reasons"])

    def test_duplicate_policy_case_ids_rejected(self) -> None:
        payload = copy.deepcopy(self.payload)
        payload["cases"].append(copy.deepcopy(payload["cases"][0]))
        with self.assertRaisesRegex(ValueError, "duplicate case_id"):
            policy.evaluate_input(payload)

    def test_policy_input_rejects_malformed_case_row(self) -> None:
        with self.assertRaisesRegex(ValueError, "each policy case must be an object"):
            policy.evaluate_input({"schema_version": policy.INPUT_SCHEMA, "policy_id": "x", "cases": [None]})


if __name__ == "__main__":
    unittest.main(verbosity=2)
