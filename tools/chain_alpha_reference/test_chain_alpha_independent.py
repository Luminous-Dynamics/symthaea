# SPDX-License-Identifier: Apache-2.0
import unittest
from itertools import combinations

import chain_alpha_independent as audit


def all_product_monomials():
    return [
        tuple(sorted(((s1, i1), (s2, i2))))
        for s1, s2 in combinations(sorted(audit.SLOT_DIM), 2)
        for i1 in range(audit.SLOT_DIM[s1] ** 2 - 1)
        for i2 in range(audit.SLOT_DIM[s2] ** 2 - 1)
    ]


class IndependentChainAlphaTests(unittest.TestCase):
    def test_traceless_bases_have_declared_dimensions(self):
        self.assertEqual(len(audit.BASES[2]), 3)
        self.assertEqual(len(audit.BASES[3]), 8)
        for d, basis in audit.BASES.items():
            self.assertEqual(len(basis), d * d - 1)
            for matrix in basis:
                self.assertEqual(sum(matrix[i][i] for i in range(d)), 0)

    def test_basis_is_frobenius_orthogonal(self):
        for d, basis in audit.BASES.items():
            for i, left in enumerate(basis):
                for j, right in enumerate(basis):
                    if i != j:
                        self.assertEqual(audit.frobenius_pair(left, right), 0)

    def test_qubit_commutators_each_reduce_to_one_basis_element(self):
        pairs = list(combinations(range(3), 2))
        self.assertEqual(len(pairs), 3)
        for i, j in pairs:
            expansion = audit.commutator_coefficients(2, i, j)
            self.assertEqual(len(expansion), 1)
            self.assertEqual(abs(expansion[0][1]), 2)

    def test_169_raw_products_and_169_eigenrecords(self):
        product_records = audit.enumerate_product_records()
        self.assertEqual(len(all_product_monomials()), 169)
        self.assertEqual(len(product_records), 169)

    def test_three_commutator_records_are_independently_constructed(self):
        records = audit.enumerate_commutator_records()
        self.assertEqual(len(records), 3)
        for descriptor in records:
            self.assertEqual(
                audit.exchange_record(descriptor.record),
                audit.negate_record(descriptor.record),
            )
            self.assertEqual(descriptor.own_exchange_sign, -1)

    def test_full_reconstruction_matches_reported_radical_multiplicities(self):
        result = audit.reconstruct()
        self.assertEqual(result["product_terms"], 169)
        self.assertEqual(result["product_eigenrecords"], 169)
        self.assertEqual(result["commutator_records"], 3)
        self.assertEqual(result["total_records"], 172)
        self.assertEqual(
            result["weight_counts"], {"1": 79, "2": 48, "3": 42, "6": 3}
        )
        self.assertEqual(result["readout_dimension"], 31104)

    def test_sector_multiplicities(self):
        result = audit.reconstruct()
        self.assertEqual(
            result["sector_counts"],
            {
                "X-1_Y-1": 3,
                "X-1_Y+1": 42,
                "X+1_Y-1": 48,
                "X+1_Y+1": 79,
            },
        )

    def test_exact_radical_expression_inverse(self):
        result = audit.reconstruct()
        self.assertTrue(
            result["alpha_inverse_candidate"].startswith(
                "137.035999189566155029183744020866"
            )
        )
        self.assertTrue(
            result["alpha_candidate"].startswith("0.007297352563662260254797635588")
        )

    def test_product_enumeration_order_is_semantics_preserving(self):
        forward = audit.reconstruct(product_order=all_product_monomials())
        reverse = audit.reconstruct(product_order=list(reversed(all_product_monomials())))
        self.assertEqual(forward["weight_counts"], reverse["weight_counts"])
        self.assertEqual(forward["sector_counts"], reverse["sector_counts"])
        self.assertEqual(forward["record_sha256"], reverse["record_sha256"])

    def test_basis_order_is_semantics_preserving(self):
        original = audit.BASES
        try:
            audit.BASES = {
                dimension: tuple(reversed(basis))
                for dimension, basis in original.items()
            }
            reversed_basis_result = audit.reconstruct()
        finally:
            audit.BASES = original
        original_result = audit.reconstruct()
        self.assertEqual(
            original_result["weight_counts"], reversed_basis_result["weight_counts"]
        )
        self.assertEqual(
            original_result["alpha_inverse_candidate"],
            reversed_basis_result["alpha_inverse_candidate"],
        )

    def test_removing_commutator_clause_is_detected(self):
        result = audit.reconstruct(include_commutators=False)
        self.assertEqual(result["total_records"], 169)
        self.assertEqual(result["weight_counts"]["6"], 0)
        self.assertNotEqual(
            result["alpha_inverse_candidate"],
            audit.reconstruct()["alpha_inverse_candidate"],
        )

    def test_no_link_exchange_is_detected_as_alternative_semantics(self):
        identity_link_exchange = {"Q": "Q", "q1": "q1", "q2": "q2"}
        result = audit.reconstruct(link_exchange=identity_link_exchange)
        self.assertNotEqual(
            result["weight_counts"], audit.reconstruct()["weight_counts"]
        )
        self.assertNotEqual(
            result["alpha_inverse_candidate"],
            audit.reconstruct()["alpha_inverse_candidate"],
        )

    def test_wrong_read_exchange_is_rejected_for_commutator_clause(self):
        identity_read_exchange = {1: 1, 2: 2, 3: 3, 4: 4}
        with self.assertRaises(ArithmeticError):
            audit.reconstruct(read_exchange=identity_read_exchange)

    def test_full_product_population_is_explicit(self):
        pairs = [(s1, s2) for s1, s2 in combinations(sorted(audit.SLOT_DIM), 2)]
        expected = {
            (1, 2): 24,
            (1, 3): 64,
            (1, 4): 24,
            (2, 3): 24,
            (2, 4): 9,
            (3, 4): 24,
        }
        actual = {}
        for s1, s2 in pairs:
            actual[(s1, s2)] = (
                (audit.SLOT_DIM[s1] ** 2 - 1)
                * (audit.SLOT_DIM[s2] ** 2 - 1)
            )
        self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
