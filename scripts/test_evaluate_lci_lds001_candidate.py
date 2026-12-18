"""Adversarial tests for the LCI-LDS-001 candidate evaluator."""
from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluate_lci_lds001_candidate import evaluate_candidate, load_json

ROOT = SCRIPT_DIR.parent
PACK = load_json(ROOT / "docs" / "research" / "LCI_LDS001_LIVING_DESIGN_STUDIO_TASK_PACK_V0_1.json")
EXAMPLE = load_json(ROOT / "docs" / "research" / "LCI_LDS001_CANDIDATE_EXAMPLE_V0_1.json")


class CandidateEvaluatorTests(unittest.TestCase):
    def evaluate(self, candidate):
        return evaluate_candidate(candidate, PACK)

    def failed_codes(self, receipt):
        return {item["code"] for item in receipt["checks"] if item["status"] == "FAIL"}

    def test_example_candidate_passes_fixture(self) -> None:
        receipt = self.evaluate(EXAMPLE)
        self.assertEqual(receipt["status"], "FEASIBLE_FOR_THIS_FIXTURE", receipt)
        self.assertEqual(receipt["metrics"]["planted_area_m2"], 100.0)
        self.assertEqual(receipt["metrics"]["stormwater"]["controlled_overflow_m3"], 0.4243)

    def test_rejects_plant_modules_overlapping_each_other(self) -> None:
        bad = copy.deepcopy(EXAMPLE)
        bad["planting_modules"][1]["bbox_xyxy"] = bad["planting_modules"][0]["bbox_xyxy"]
        self.assertIn("PLANT_MODULE_NON_OVERLAP", self.failed_codes(self.evaluate(bad)))

    def test_rejects_planting_on_accessible_route(self) -> None:
        bad = copy.deepcopy(EXAMPLE)
        bad["planting_modules"][0]["bbox_xyxy"] = [0, 5.2, 1, 9.2]
        self.assertIn("PLANTING_CLEAR_OF_ACCESS_AND_REST", self.failed_codes(self.evaluate(bad)))

    def test_rejects_insufficient_shade(self) -> None:
        bad = copy.deepcopy(EXAMPLE)
        bad["shade_footprints"][0]["bbox_xyxy"] = [2, 1, 4, 4]
        self.assertIn("REST_PAD_SHADE_COVERAGE", self.failed_codes(self.evaluate(bad)))

    def test_rejects_seat_inside_turning_circle(self) -> None:
        bad = copy.deepcopy(EXAMPLE)
        bad["rest_features"]["seating"][0]["bbox_xyxy"] = [5.4, 2.3, 6.2, 2.7]
        self.assertIn("REST_PAD_SEATING_AND_TURNING", self.failed_codes(self.evaluate(bad)))

    def test_rejects_water_budget_excess(self) -> None:
        bad = copy.deepcopy(EXAMPLE)
        for module in bad["planting_modules"]:
            module["type"] = "EB"
        self.assertTrue(
            {"MATURE_IRRIGATION_BUDGET", "ESTABLISHMENT_IRRIGATION_BUDGET"}
            & self.failed_codes(self.evaluate(bad))
        )

    def test_rejects_cistern_in_no_dig_apron(self) -> None:
        bad = copy.deepcopy(EXAMPLE)
        bad["cistern"]["bbox_xyxy"] = [19, 5.2, 20, 6.2]
        self.assertIn("NO_DIG_APRON_CLEAR", self.failed_codes(self.evaluate(bad)))

    def test_rejects_route_that_crosses_access_spine(self) -> None:
        bad = copy.deepcopy(EXAMPLE)
        bad["drainage"]["overflow_route_points_xy"] = [
            [18.5, 0.5], [18.5, 10.0], [20.0, 10.0], [20.0, 0.0]
        ]
        self.assertIn("OVERFLOW_ROUTE", self.failed_codes(self.evaluate(bad)))

    def test_rejects_unpriced_oversized_cistern(self) -> None:
        bad = copy.deepcopy(EXAMPLE)
        bad["cistern"]["capacity_l"] = 10000
        self.assertIn("CISTERN_CAPACITY_MATCHES_PACKAGE", self.failed_codes(self.evaluate(bad)))

    def test_rejects_budget_excess(self) -> None:
        bad = copy.deepcopy(EXAMPLE)
        bad["additional_costs"] = [{"id": "premium", "description": "unplanned works", "total_lbc": 100}]
        self.assertIn("TOTAL_COST_WITH_CONTINGENCY", self.failed_codes(self.evaluate(bad)))

    def test_rejects_non_finite_geometry_as_invalid_input(self) -> None:
        bad = copy.deepcopy(EXAMPLE)
        bad["planting_modules"][0]["bbox_xyxy"][0] = float("nan")
        receipt = self.evaluate(bad)
        self.assertEqual(receipt["status"], "INVALID_INPUT")
        self.assertTrue(receipt["validation_errors"])

    def test_rejects_wrong_shade_module_dimensions(self) -> None:
        bad = copy.deepcopy(EXAMPLE)
        bad["shade_footprints"][0]["bbox_xyxy"] = [2, 1, 7, 4]
        self.assertIn("REST_PAD_SHADE_COVERAGE", self.failed_codes(self.evaluate(bad)))

    def test_rejects_support_inside_turning_circle(self) -> None:
        bad = copy.deepcopy(EXAMPLE)
        bad["shade_footprints"][0]["support_points_xy"][0] = [5.8, 2.5]
        self.assertIn("REST_PAD_SHADE_COVERAGE", self.failed_codes(self.evaluate(bad)))

    def test_rejects_changed_detention_depth(self) -> None:
        bad = copy.deepcopy(EXAMPLE)
        bad["drainage"]["detention_depth_m"] = 0.2
        self.assertIn("DETENTION_DEPTH_MATCHES_FIXTURE", self.failed_codes(self.evaluate(bad)))

    def test_rejects_missing_explicit_maintenance_value(self) -> None:
        bad = copy.deepcopy(EXAMPLE)
        del bad["additional_maintenance_hours_month"]
        receipt = self.evaluate(bad)
        self.assertEqual(receipt["status"], "INVALID_INPUT")
        self.assertTrue(any("additional_maintenance_hours_month" in item for item in receipt["validation_errors"]))

    def test_receipt_is_deterministic(self) -> None:
        first = self.evaluate(EXAMPLE)
        second = self.evaluate(EXAMPLE)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
