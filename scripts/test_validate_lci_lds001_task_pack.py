"""Adversarial integrity checks for the LCI-LDS-001 public task pack."""
from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from validate_lci_lds001_task_pack import load_task_pack, validate_task_pack


class LivingDesignTaskPackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pack = load_task_pack()

    def test_public_fixture_is_internally_consistent(self) -> None:
        self.assertEqual(validate_task_pack(self.pack), [])

    def test_rejects_insufficient_rain_garden_storage(self) -> None:
        bad = copy.deepcopy(self.pack)
        bad["drainage"]["minimum_rain_garden_area_m2"] = 16
        bad["planting"]["minimum_rain_garden_area_m2"] = 16
        bad["planting"]["minimum_rain_garden_modules"] = 4
        errors = validate_task_pack(bad)
        self.assertTrue(any("reference storm arithmetic mismatch" in e for e in errors))

    def test_rejects_wrong_accessible_spine_width(self) -> None:
        bad = copy.deepcopy(self.pack)
        bad["site"]["fixed_geometry"]["accessible_spine"]["clear_width_m"] = 1.2
        self.assertTrue(any("clear width mismatch" in e for e in validate_task_pack(bad)))

    def test_rejects_authorization_escalation(self) -> None:
        bad = copy.deepcopy(self.pack)
        bad["authorizations"]["confirmatory_execution_authorized"] = True
        self.assertTrue(any("must not authorize" in e for e in validate_task_pack(bad)))

    def test_rejects_single_score_creativity_claim(self) -> None:
        bad = copy.deepcopy(self.pack)
        bad["evaluation"]["no_single_creativity_scalar"] = False
        self.assertTrue(any("multi-dimensional" in e for e in validate_task_pack(bad)))

    def test_rejects_budget_contingency_reduction(self) -> None:
        bad = copy.deepcopy(self.pack)
        bad["budget"]["contingency_fraction"] = 0.05
        self.assertTrue(any("contingency" in e for e in validate_task_pack(bad)))


if __name__ == "__main__":
    unittest.main()
