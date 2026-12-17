# SPDX-License-Identifier: Apache-2.0
import unittest
from decimal import Decimal
import s9_sensitivity as audit

class S9SensitivityTests(unittest.TestCase):
    def test_all_published_s9_rows_are_preserved(self):
        report=audit.build_report()
        self.assertEqual(report["variant_count"],18)
        self.assertEqual(report["evaluated_variant_count"],16)
        self.assertEqual(report["not_evaluated_variant_count"],2)

    def test_selected_candidate_matches_published_inverse(self):
        report=audit.build_report()
        self.assertTrue(report["selected_inverse_alpha"].startswith("137.035999189566155029183744020866"))

    def test_two_author_reported_near_variants_are_near_selected_not_measurement(self):
        report=audit.build_report()
        rows={r["variant_id"]:r for r in report["variants"]}
        for key in ("ends_swapped","commutator_x_only"):
            delta=abs(Decimal(rows[key]["relative_delta_from_selected_percent"]))
            self.assertLess(delta,Decimal("1"))
        for key in ("ends_swapped","commutator_x_only"):
            sigmas=[abs(Decimal(x["standardized_residual_sigma"])) for x in rows[key]["measurement_residuals"]]
            self.assertGreater(min(sigmas),Decimal("1000000"))

    def test_selected_candidate_residuals_reproduce_paper_order_of_magnitude(self):
        report=audit.build_report()
        row=next(r for r in report["variants"] if r["variant_id"]=="selected")
        values={x["measurement_id"]:Decimal(x["standardized_residual_sigma"]) for x in row["measurement_residuals"]}
        self.assertAlmostEqual(float(values["electron_g2_2023"]),1.571,places=2)
        self.assertAlmostEqual(float(values["rubidium_recoil_2020"]),-1.494,places=2)
        self.assertAlmostEqual(float(values["cesium_recoil_2018"]),5.317,places=2)
        self.assertAlmostEqual(float(values["codata_2022"]),0.598,places=2)

    def test_codata_is_explicitly_not_independent(self):
        report=audit.build_report()
        m=next(x for x in report["measurements"] if x["id"]=="codata_2022")
        self.assertEqual(m["kind"],"recommended_adjustment_not_independent_experiment")

    def test_unmeasured_variants_have_no_invented_outputs(self):
        report=audit.build_report()
        for row in report["variants"]:
            if row["status"]=="not_evaluated":
                self.assertIsNone(row["inverse_alpha_candidate"])
                self.assertIsNone(row["measurement_residuals"])

    def test_mutants_not_mislabeled_as_independently_admissible_models(self):
        report=audit.build_report()
        for row in report["variants"]:
            if row["variant_id"]!="selected" and row["status"]!="not_evaluated":
                self.assertEqual(row["status"],"evaluated_alternative")
                self.assertTrue(row["author_reason"])

    def test_result_is_deterministic(self):
        self.assertEqual(audit.build_report(),audit.build_report())

if __name__=="__main__":
    unittest.main()
