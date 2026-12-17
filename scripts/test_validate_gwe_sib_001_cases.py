#!/usr/bin/env python3
"""Unit tests for validate_gwe_sib_001_cases.py (standard library only)."""
from __future__ import annotations

import copy
import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VALIDATOR_PATH = ROOT / "scripts" / "validate_gwe_sib_001_cases.py"
CASE_PATH = ROOT / "docs" / "research" / "gwe-sib-001" / "pilot_cases.jsonl"

SPEC = importlib.util.spec_from_file_location("gwe_case_validator", VALIDATOR_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"cannot load validator module from {VALIDATOR_PATH}")
VALIDATOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VALIDATOR)


class PilotCorpusValidatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pilot_rows = VALIDATOR.load_jsonl(CASE_PATH)

    def test_committed_pilot_corpus_passes(self) -> None:
        self.assertEqual(VALIDATOR.validate_rows(self.pilot_rows, "pilot"), [])

    def test_duplicate_case_id_is_rejected(self) -> None:
        rows = copy.deepcopy(self.pilot_rows)
        rows[1]["case_id"] = rows[0]["case_id"]
        errors = VALIDATOR.validate_rows(rows, "pilot")
        self.assertTrue(any("duplicate case IDs" in error for error in errors))

    def test_prefix_family_mismatch_is_rejected(self) -> None:
        rows = copy.deepcopy(self.pilot_rows)
        rows[0]["family"] = "state_persistence"
        errors = VALIDATOR.validate_rows(rows, "pilot")
        self.assertTrue(any("does not match ID family" in error for error in errors))

    def test_wrong_negative_control_is_rejected(self) -> None:
        rows = copy.deepcopy(self.pilot_rows)
        rows[-1]["negative_control"] = False
        errors = VALIDATOR.validate_rows(rows, "pilot")
        self.assertTrue(any("negative-control set" in error for error in errors))

    def test_empty_invariant_array_is_rejected(self) -> None:
        rows = copy.deepcopy(self.pilot_rows)
        rows[0]["hard_invariants"] = []
        errors = VALIDATOR.validate_rows(rows, "pilot")
        self.assertTrue(any("hard_invariants must be a non-empty array" in error for error in errors))

    def test_expanded_profile_accepts_twenty_cases_per_family(self) -> None:
        rows = []
        prefix_for_family = {
            "identity_revisit": "I",
            "state_persistence": "S",
            "cross_view_geometry": "G",
            "surgical_edit": "E",
            "causal_counterfactual": "C",
            "epistemic_intent": "U",
        }
        source_by_family = {row["family"]: row for row in self.pilot_rows}
        for family, prefix in prefix_for_family.items():
            for ordinal in range(1, 21):
                row = copy.deepcopy(source_by_family[family])
                row["case_id"] = f"GWE-001-{prefix}{ordinal:02d}"
                row["negative_control"] = False
                rows.append(row)
        self.assertEqual(VALIDATOR.validate_rows(rows, "expanded"), [])


if __name__ == "__main__":
    unittest.main()
