# SPDX-License-Identifier: Apache-2.0
import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import gpt_reference as gpt


class GPTFiniteReferenceTests(unittest.TestCase):
    def test_rebit_nonlocal_direction_is_symmetric_and_involution(self):
        r = gpt.real_two_rebit_composite_witness()
        self.assertTrue(r["g_symmetric"])
        self.assertTrue(r["g_squared_identity"])
        self.assertEqual(r["trace_g"], "0")

    def test_rebit_composite_has_one_extra_global_degree(self):
        r = gpt.real_two_rebit_composite_witness()
        self.assertEqual(r["two_rebit_global_symmetric_operator_dimension"], 10)
        self.assertEqual(r["two_rebit_local_product_span_dimension"], 9)
        self.assertEqual(r["global_nonlocal_direction_dimension"], 1)

    def test_rebit_states_are_normalized_positive_and_locally_indistinguishable(self):
        r = gpt.real_two_rebit_composite_witness()
        self.assertEqual(r["rho_plus_trace"], "1")
        self.assertEqual(r["rho_minus_trace"], "1")
        self.assertTrue(r["rho_positive"])
        self.assertTrue(r["all_product_effects_equal_on_pair"])

    def test_global_rebit_effect_distinguishes_states(self):
        r = gpt.real_two_rebit_composite_witness()
        self.assertEqual(r["global_effect_probability_plus"], "3/4")
        self.assertEqual(r["global_effect_probability_minus"], "1/4")
        self.assertTrue(r["global_effect_distinguishes"])
        self.assertTrue(r["global_effect_projector"])

    def test_local_tomography_dimension_counts_for_classical_and_complex(self):
        p = gpt.model_profiles()
        self.assertEqual(p["classical_bit"]["two_system_operator_dimension"], 4)
        self.assertEqual(p["classical_bit"]["local_product_span_dimension"], 4)
        self.assertEqual(p["complex_qubit"]["two_system_operator_dimension"], 16)
        self.assertEqual(p["complex_qubit"]["local_product_span_dimension"], 16)

    def test_pr_box_probabilities_normalize(self):
        for x in (0, 1):
            for y in (0, 1):
                total = sum(
                    (gpt.pr_box_probability(x, y, a, b) for a in (0, 1) for b in (0, 1))
                )
                self.assertEqual(total, 1)

    def test_pr_box_is_no_signalling(self):
        self.assertTrue(gpt.run_reference()["pr_box_no_signalling"])

    def test_chsh_separates_classical_quantum_and_pr_box(self):
        self.assertEqual(gpt.local_deterministic_chsh_max(), 2)
        self.assertEqual(gpt.quantum_tsirelson_chsh(), str(2 * (2**0.5)))
        self.assertEqual(gpt.pr_box_chsh(), 4)

    def test_all_models_have_explicit_claim_ceiling(self):
        result = gpt.run_reference()
        self.assertIn("not a full GPT reconstruction", result["claim_ceiling"])


if __name__ == "__main__":
    unittest.main()
