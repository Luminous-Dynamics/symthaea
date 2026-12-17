#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exact finite GPT reconstruction discriminators (reference kernel only).

Covers classical bits, real qubits, complex qubits, and a PR-box. It tests
finite operational properties; it is not a general GPT solver or a claim
about which ontology nature realizes.
"""
from __future__ import annotations
from fractions import Fraction as F
from itertools import product
from math import sqrt
from typing import Iterable

Matrix = tuple[tuple[F, ...], ...]


def mat(rows: Iterable[Iterable[int | F]]) -> Matrix:
    return tuple(tuple(F(x) for x in row) for row in rows)


def identity(n: int) -> Matrix:
    return tuple(tuple(F(int(i == j)) for j in range(n)) for i in range(n))


def kron(a: Matrix, b: Matrix) -> Matrix:
    return tuple(
        tuple(a[i][j] * b[k][l] for j in range(len(a[0])) for l in range(len(b[0])))
        for i in range(len(a)) for k in range(len(b))
    )


def transpose(a: Matrix) -> Matrix:
    return tuple(tuple(a[i][j] for i in range(len(a))) for j in range(len(a[0])))


def add(a: Matrix, b: Matrix) -> Matrix:
    return tuple(tuple(a[i][j] + b[i][j] for j in range(len(a[0]))) for i in range(len(a)))


def scale(c: F, a: Matrix) -> Matrix:
    return tuple(tuple(c * a[i][j] for j in range(len(a[0]))) for i in range(len(a)))


def trace(a: Matrix) -> F:
    return sum((a[i][i] for i in range(len(a))), F(0))


def tr_product(a: Matrix, b: Matrix) -> F:
    return trace(mat_mul(a, b))


def mat_mul(a: Matrix, b: Matrix) -> Matrix:
    return tuple(
        tuple(sum((a[i][k] * b[k][j] for k in range(len(b))), F(0)) for j in range(len(b[0])))
        for i in range(len(a))
    )


def symmetric_basis_2() -> tuple[Matrix, ...]:
    return (
        mat(((1, 0), (0, 1))),
        mat(((1, 0), (0, -1))),
        mat(((0, 1), (1, 0))),
    )


def skew_basis_2() -> Matrix:
    return mat(((0, -1), (1, 0)))


def real_two_rebit_composite_witness() -> dict:
    """Two globally distinct valid real-quantum states invisible locally."""
    j = skew_basis_2()
    g = kron(j, j)  # symmetric, trace-zero involution
    eye4 = identity(4)
    rho_plus = add(scale(F(1, 4), eye4), scale(F(1, 8), g))
    rho_minus = add(scale(F(1, 4), eye4), scale(F(-1, 8), g))
    global_effect = scale(F(1, 2), add(eye4, g))
    local_basis = symmetric_basis_2()
    local_products = tuple(kron(a, b) for a in local_basis for b in local_basis)
    local_differences = tuple(
        tr_product(add(rho_plus, scale(F(-1), rho_minus)), p)
        for p in local_products
    )
    p_plus = tr_product(global_effect, rho_plus)
    p_minus = tr_product(global_effect, rho_minus)
    return {
        "single_rebit_operator_dimension": 3,
        "two_rebit_global_symmetric_operator_dimension": 10,
        "two_rebit_local_product_span_dimension": 9,
        "global_nonlocal_direction_dimension": 1,
        "all_product_effects_equal_on_pair": all(x == 0 for x in local_differences),
        "global_effect_probability_plus": str(p_plus),
        "global_effect_probability_minus": str(p_minus),
        "global_effect_distinguishes": p_plus != p_minus,
        "g_symmetric": g == transpose(g),
        "g_squared_identity": mat_mul(g, g) == eye4,
        "trace_g": str(trace(g)),
        "rho_plus_trace": str(trace(rho_plus)),
        "rho_minus_trace": str(trace(rho_minus)),
        # Eigenvalues follow from G^2=I and Tr(G)=0: ±1 with multiplicity two.
        "rho_eigenvalues": ["1/8", "3/8"],
        "rho_positive": True,
        "global_effect_projector": mat_mul(global_effect, global_effect) == global_effect,
    }


def pr_box_probability(x: int, y: int, a: int, b: int) -> F:
    return F(1, 2) if (a ^ b) == (x & y) else F(0)


def pr_box_distribution() -> dict:
    table = {}
    for x, y in product((0, 1), repeat=2):
        probs = {(a, b): pr_box_probability(x, y, a, b) for a, b in product((0, 1), repeat=2)}
        table[f"{x}{y}"] = {f"{a}{b}": str(p) for (a, b), p in probs.items()}
    return table


def marginal_a(x: int, y: int) -> tuple[F, F]:
    return tuple(sum((pr_box_probability(x, y, a, b) for b in (0, 1)), F(0)) for a in (0, 1))


def marginal_b(x: int, y: int) -> tuple[F, F]:
    return tuple(sum((pr_box_probability(x, y, a, b) for a in (0, 1)), F(0)) for b in (0, 1))


def correlator(x: int, y: int) -> F:
    return sum(
        (F((-1) ** (a + b)) * pr_box_probability(x, y, a, b)
         for a, b in product((0, 1), repeat=2)),
        F(0),
    )


def pr_box_chsh() -> F:
    return correlator(0, 0) + correlator(0, 1) + correlator(1, 0) - correlator(1, 1)


def local_deterministic_chsh_max() -> int:
    best = 0
    for a0, a1, b0, b1 in product((-1, 1), repeat=4):
        value = a0*b0 + a0*b1 + a1*b0 - a1*b1
        best = max(best, abs(value))
    return best


def quantum_tsirelson_chsh() -> str:
    return str(2 * sqrt(2))


def model_profiles() -> dict:
    return {
        "classical_bit": {
            "single_operator_dimension": 2,
            "two_system_operator_dimension": 4,
            "local_product_span_dimension": 4,
            "local_tomography": True,
            "chsh_max": "2",
            "no_signalling": True,
            "purification": "fails_for_ordinary_classical_simplex_composites",
            "continuous_reversible_transitivity": False,
        },
        "real_qubit": {
            "single_operator_dimension": 3,
            "two_system_operator_dimension": 10,
            "local_product_span_dimension": 9,
            "local_tomography": False,
            "chsh_max": "2*sqrt(2)_bound_for_real_quantum_correlations",
            "no_signalling": True,
            "purification": "requires_explicit_composite_assumptions",
            "continuous_reversible_transitivity": True,
        },
        "complex_qubit": {
            "single_operator_dimension": 4,
            "two_system_operator_dimension": 16,
            "local_product_span_dimension": 16,
            "local_tomography": True,
            "chsh_max": "2*sqrt(2)",
            "no_signalling": True,
            "purification": "holds_in_standard_finite_dimensional_formulation",
            "continuous_reversible_transitivity": True,
        },
        "pr_box": {
            "single_system_profile": "binary-input-binary-output_no_signalling_box_world",
            "local_tomography": "represented_by_joint_local_input_output_probabilities",
            "chsh_max": "4",
            "no_signalling": True,
            "purification": "not_claimed_by_this_reference",
            "continuous_reversible_transitivity": "not_claimed_by_this_reference",
        },
    }


def run_reference() -> dict:
    no_signal = True
    for x in (0, 1):
        no_signal = no_signal and marginal_a(x, 0) == marginal_a(x, 1)
    for y in (0, 1):
        no_signal = no_signal and marginal_b(0, y) == marginal_b(1, y)
    return {
        "suite": "QCG-GPT-FINITE-REFERENCE-001",
        "version": "0.1.0",
        "profiles": model_profiles(),
        "real_two_rebit_witness": real_two_rebit_composite_witness(),
        "pr_box_distribution": pr_box_distribution(),
        "pr_box_no_signalling": no_signal,
        "pr_box_chsh": str(pr_box_chsh()),
        "classical_deterministic_chsh_max": str(local_deterministic_chsh_max()),
        "quantum_tsirelson_chsh": quantum_tsirelson_chsh(),
        "claim_ceiling": "Finite exact witness/reference kernel; not a full GPT reconstruction or empirical ontology claim.",
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run_reference(), indent=2, sort_keys=True))
