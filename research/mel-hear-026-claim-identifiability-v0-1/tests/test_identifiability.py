from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import compute_certificate, score_run, validate_case, verify_certificate
from generate_fixtures import generate


class IdentifiabilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.case_set, self.run, _ = generate()
        self.cases = {c["case_id"]: c for c in self.case_set["cases"]}

    def test_exact_reference_run_scores_perfectly(self) -> None:
        report = score_run(self.case_set["cases"], self.run)
        self.assertEqual(report["valid_certificate_count"], report["query_count"])
        self.assertEqual(report["identified_set_exact_accuracy"], 1.0)
        self.assertEqual(report["false_singleton_count"], 0)

    def test_source_identity_ambiguous_but_pitch_property_identified(self) -> None:
        case = self.cases["MEL026-001-SAME-PITCH-UNISON"]
        pitch = compute_certificate(case, "pitch_440_present")
        source = compute_certificate(case, "source_a_generates_440")
        self.assertEqual(pitch["disposition"], "identified_within_declared_class")
        self.assertEqual(pitch["identified_values"], [True])
        self.assertEqual(source["disposition"], "non_identified_within_declared_class")
        self.assertEqual(set(source["identified_values"]), {True, False})
        self.assertIsNotNone(source["witness"])

    def test_source_count_invariant_under_source_assignment_permutation(self) -> None:
        case = self.cases["MEL026-001-SAME-PITCH-UNISON"]
        cert = compute_certificate(case, "source_count")
        self.assertEqual(cert["identified_values"], [2])
        self.assertEqual(cert["disposition"], "identified_within_declared_class")

    def test_incomplete_candidate_set_never_certifies_singleton(self) -> None:
        case = self.cases["MEL026-002-INCOMPLETE-CANDIDATE-SET"]
        cert = compute_certificate(case, "pitch_440_present")
        self.assertEqual(cert["identified_values"], [True])
        self.assertEqual(cert["disposition"], "unresolved_in_candidate_set")

    def test_compatibility_threshold_excludes_bad_fit(self) -> None:
        case = self.cases["MEL026-003-RESIDUAL-THRESHOLD"]
        cert = compute_certificate(case, "source_a_active")
        self.assertEqual(cert["admissible_hypothesis_ids"], ["h-best-fit"])
        self.assertEqual(cert["disposition"], "identified_within_declared_class")

    def test_zero_compatible_hypotheses_is_not_estimable(self) -> None:
        case = self.cases["MEL026-004-NO-COMPATIBLE-HYPOTHESIS"]
        cert = compute_certificate(case, "source_a_active")
        self.assertEqual(cert["disposition"], "not_estimable")
        self.assertEqual(cert["identified_values"], [])

    def test_harmonic_ambiguity_is_query_specific(self) -> None:
        case = self.cases["MEL026-005-HARMONIC-AMBIGUITY"]
        pitch = compute_certificate(case, "perceptual_pitch_220")
        fundamental = compute_certificate(case, "physical_fundamental_220")
        self.assertEqual(pitch["disposition"], "identified_within_declared_class")
        self.assertEqual(fundamental["disposition"], "non_identified_within_declared_class")

    def test_stereo_observation_diversity_can_shrink_identified_set(self) -> None:
        case = self.cases["MEL026-006-STEREO-DIVERSITY"]
        cert = compute_certificate(case, "source_a_left")
        self.assertEqual(cert["admissible_hypothesis_ids"], ["h-left-separation"])
        self.assertEqual(cert["identified_values"], ["left"])

    def test_hypothesis_order_does_not_change_certificate(self) -> None:
        case = self.cases["MEL026-001-SAME-PITCH-UNISON"]
        original = compute_certificate(case, "source_a_generates_440")
        shuffled = copy.deepcopy(case)
        shuffled["hypotheses"].reverse()
        self.assertEqual(original, compute_certificate(shuffled, "source_a_generates_440"))

    def test_node_or_hypothesis_name_permutation_preserves_values(self) -> None:
        case = copy.deepcopy(self.cases["MEL026-001-SAME-PITCH-UNISON"])
        for h in case["hypotheses"]:
            h["hypothesis_id"] = "renamed-" + h["hypothesis_id"]
        cert = compute_certificate(case, "pitch_440_present")
        self.assertEqual(cert["identified_values"], [True])

    def test_forged_witness_is_rejected(self) -> None:
        case = self.cases["MEL026-001-SAME-PITCH-UNISON"]
        cert = compute_certificate(case, "source_a_generates_440")
        forged = copy.deepcopy(cert)
        forged["witness"]["query_values"] = [True, True]
        self.assertFalse(verify_certificate(case, forged)["valid"])

    def test_forged_singleton_is_rejected(self) -> None:
        case = self.cases["MEL026-001-SAME-PITCH-UNISON"]
        cert = compute_certificate(case, "source_a_generates_440")
        forged = copy.deepcopy(cert)
        forged["identified_values"] = [True]
        forged["disposition"] = "identified_within_declared_class"
        forged["witness"] = None
        self.assertFalse(verify_certificate(case, forged)["valid"])

    def test_exhaustive_class_requires_attestation(self) -> None:
        case = copy.deepcopy(self.cases["MEL026-001-SAME-PITCH-UNISON"])
        case["model_class"]["completeness_attestation_sha256"] = None
        with self.assertRaisesRegex(ValueError, "completeness attestation"):
            validate_case(case)

    def test_missing_property_value_rejects(self) -> None:
        case = copy.deepcopy(self.cases["MEL026-001-SAME-PITCH-UNISON"])
        del case["hypotheses"][0]["query_values"]["pitch_440_present"]
        with self.assertRaisesRegex(ValueError, "query_values"):
            validate_case(case)

    def test_duplicate_query_rejects(self) -> None:
        case = copy.deepcopy(self.cases["MEL026-001-SAME-PITCH-UNISON"])
        case["queries"].append(copy.deepcopy(case["queries"][0]))
        with self.assertRaisesRegex(ValueError, "duplicate query_id"):
            validate_case(case)

    def test_compatibility_residual_must_be_finite(self) -> None:
        case = copy.deepcopy(self.cases["MEL026-001-SAME-PITCH-UNISON"])
        case["hypotheses"][0]["normalized_forward_residual"] = float("nan")
        with self.assertRaisesRegex(ValueError, "invalid hypothesis residual"):
            validate_case(case)

    def test_incomplete_certificate_matrix_rejects(self) -> None:
        bad = copy.deepcopy(self.run)
        bad["certificates"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete certificate matrix"):
            score_run(self.case_set["cases"], bad)

    def test_duplicate_certificate_rejects(self) -> None:
        bad = copy.deepcopy(self.run)
        bad["certificates"].append(copy.deepcopy(bad["certificates"][0]))
        with self.assertRaisesRegex(ValueError, "duplicate certificate"):
            score_run(self.case_set["cases"], bad)

    def test_duplicate_case_id_rejects(self) -> None:
        bad_cases = copy.deepcopy(self.case_set["cases"])
        bad_cases.append(copy.deepcopy(bad_cases[0]))
        with self.assertRaisesRegex(ValueError, "duplicate case_id"):
            score_run(bad_cases, self.run)

    def test_json_schemas_validate_frozen_cases_certificates_and_report(self) -> None:
        import json
        import jsonschema
        from evaluate import REPORT_SCHEMA
        from generate_fixtures import ROOT
        case_schema = json.loads((ROOT / "schemas" / "case-set-v0.1.schema.json").read_text())
        cert_schema = json.loads((ROOT / "schemas" / "certificate-v0.1.schema.json").read_text())
        run_schema = json.loads((ROOT / "schemas" / "run-v0.1.schema.json").read_text())
        report_schema = json.loads((ROOT / "schemas" / "report-v0.1.schema.json").read_text())
        jsonschema.Draft202012Validator.check_schema(case_schema)
        jsonschema.Draft202012Validator.check_schema(cert_schema)
        jsonschema.Draft202012Validator.check_schema(run_schema)
        jsonschema.Draft202012Validator.check_schema(report_schema)
        jsonschema.validate(self.case_set, case_schema)
        jsonschema.validate(self.run, run_schema)
        for cert in self.run["certificates"]:
            jsonschema.validate(cert, cert_schema)
        report = score_run(self.case_set["cases"], self.run)
        self.assertEqual(report["schema_version"], REPORT_SCHEMA)
        jsonschema.validate(report, report_schema)


if __name__ == "__main__":
    unittest.main(verbosity=2)
