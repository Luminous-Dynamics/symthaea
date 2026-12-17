# SPDX-License-Identifier: AGPL-3.0-or-later
import unittest
import causal_link_bias_audit as audit

class CausalLinkBiasAuditTests(unittest.TestCase):
    def test_vd_values(self):
        self.assertAlmostEqual(audit.v_d(1), 0.5, 14)
        self.assertAlmostEqual(audit.v_d(2), 3.141592653589793 / 12, 14)
        self.assertAlmostEqual(audit.v_d(3), 3.141592653589793 / 24, 14)

    def test_dimension_guard(self):
        with self.assertRaises(ValueError):
            audit.v_d(4)

    def test_milne_cartesian_agree_all_dimensions(self):
        for d in (1, 2, 3):
            self.assertLess(
                abs(audit.mean_tau_milne(d, 128000, 1) - audit.mean_tau_cartesian(d, 128000, 1)),
                2e-9,
            )

    def test_recorded_mean_tau_values(self):
        expected = {1: 0.8444863226, 2: 0.7348663602, 3: 0.6881282865}
        for d, value in expected.items():
            self.assertAlmostEqual(audit.mean_tau_milne(d, 128000, 1), value, 8)

    def test_table_mismatch_not_overwritten(self):
        result = audit.run()
        self.assertEqual(result["table_disposition"], "UNRESOLVED_TABLE_RECONCILIATION")
        self.assertTrue(all(
            row["status"] == "UNRESOLVED_TABLE_RECONCILIATION"
            for row in result["results"]
        ))
        self.assertNotAlmostEqual(result["results"][1]["mean_hat_tau_milne"], 0.7290, 4)

    def test_eq9_low_parameter_reference(self):
        self.assertAlmostEqual(audit.expected_root_degree(2, 2, 4), 26.9252355703155, 7)

    def test_degree_positive_finite(self):
        for d in (1, 2, 3):
            value = audit.expected_root_degree(d, 128000, 1)
            self.assertGreater(value, 0)
            self.assertTrue(value < float("inf"))

    def test_adaptive_simpson_polynomial(self):
        value = audit.adaptive_simpson(lambda x: x**4 - 2*x + 3, 0, 1)
        self.assertAlmostEqual(value, 1/5 - 1 + 3, 10)

    def test_input_domain_validation(self):
        with self.assertRaises(ValueError):
            audit.mean_tau_milne(2, 0, 1)
        with self.assertRaises(ValueError):
            audit.expected_root_degree(2, 1, -1)

if __name__ == "__main__":
    unittest.main()
