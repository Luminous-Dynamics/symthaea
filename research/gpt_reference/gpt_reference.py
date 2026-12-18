#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exact finite GPT reconstruction discriminators (reference kernel only).

Covers classical bits, real qubits, complex qubits, and a PR-box. It tests
finite operational properties; it is not a general GPT solver or a claim
about which ontology nature realizes.
"""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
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
    """Return the value attained by an exact Bell-state strategy."""
    return str(bell_chsh_value())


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
        "bell_state_chsh_witness": bell_chsh_witness(),
        "tsirelson_bound": tsirelson_bound_contract(),
        "claim_ceiling": "Finite exact witness/reference kernel; not a full GPT reconstruction or empirical ontology claim.",
    }




# ---------------------------------------------------------------------------
# Exact Q(sqrt(2)) Bell-state witness: constructively attain Tsirelson's bound.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Qsqrt2:
    """Exact a + b*sqrt(2), with rational a and b."""
    rational: F = F(0)
    radical: F = F(0)

    def __add__(self, other):
        other = qsqrt2(other)
        return Qsqrt2(self.rational + other.rational, self.radical + other.radical)

    def __radd__(self, other):
        return self + other

    def __neg__(self):
        return Qsqrt2(-self.rational, -self.radical)

    def __sub__(self, other):
        return self + (-qsqrt2(other))

    def __rsub__(self, other):
        return qsqrt2(other) - self

    def __mul__(self, other):
        other = qsqrt2(other)
        return Qsqrt2(
            self.rational * other.rational + 2 * self.radical * other.radical,
            self.rational * other.radical + self.radical * other.rational,
        )

    def __rmul__(self, other):
        return self * other

    def __str__(self):
        a, b = self.rational, self.radical
        if b == 0:
            return str(a)
        if a == 0:
            if b == 1:
                return "sqrt(2)"
            if b == -1:
                return "-sqrt(2)"
            return f"{b}*sqrt(2)"
        sign = "+" if b > 0 else "-"
        magnitude = abs(b)
        radical = "sqrt(2)" if magnitude == 1 else f"{magnitude}*sqrt(2)"
        return f"{a} {sign} {radical}"


def qsqrt2(value) -> Qsqrt2:
    if isinstance(value, Qsqrt2):
        return value
    return Qsqrt2(F(value), F(0))


def q2_matrix(rows: Iterable[Iterable[int | F | Qsqrt2]]):
    return tuple(tuple(qsqrt2(x) for x in row) for row in rows)


def q2_identity(n: int):
    return tuple(
        tuple(qsqrt2(int(i == j)) for j in range(n))
        for i in range(n)
    )


def q2_add(a, b):
    return tuple(
        tuple(a[i][j] + b[i][j] for j in range(len(a[0])))
        for i in range(len(a))
    )


def q2_scale(c, a):
    c = qsqrt2(c)
    return tuple(
        tuple(c * a[i][j] for j in range(len(a[0])))
        for i in range(len(a))
    )


def q2_kron(a, b):
    return tuple(
        tuple(a[i][j] * b[k][l]
              for j in range(len(a[0])) for l in range(len(b[0])))
        for i in range(len(a)) for k in range(len(b))
    )


def q2_mat_mul(a, b):
    return tuple(
        tuple(
            sum((a[i][k] * b[k][j] for k in range(len(b))), qsqrt2(0))
            for j in range(len(b[0]))
        )
        for i in range(len(a))
    )


def q2_trace(a) -> Qsqrt2:
    return sum((a[i][i] for i in range(len(a))), qsqrt2(0))


def bell_state_density_q2():
    """|Phi+><Phi+| for (|00>+|11>)/sqrt(2), exactly rational."""
    half = F(1, 2)
    return q2_matrix((
        (half, 0, 0, half),
        (0, 0, 0, 0),
        (0, 0, 0, 0),
        (half, 0, 0, half),
    ))


def bell_observables_q2():
    """A0=Z, A1=X, B0=(Z+X)/sqrt(2), B1=(Z-X)/sqrt(2)."""
    x = q2_matrix(((0, 1), (1, 0)))
    z = q2_matrix(((1, 0), (0, -1)))
    inv_sqrt2 = Qsqrt2(F(0), F(1, 2))
    b0 = q2_scale(inv_sqrt2, q2_add(z, x))
    b1 = q2_scale(inv_sqrt2, q2_add(z, q2_scale(-1, x)))
    return (z, x), (b0, b1)


def bell_probability(x: int, y: int, a: int, b: int) -> Qsqrt2:
    """Exact P(a,b|x,y) for the Bell state and stated dichotomic observables."""
    alice, bob = bell_observables_q2()
    identity2 = q2_identity(2)
    sign_a = 1 if a == 0 else -1
    sign_b = 1 if b == 0 else -1
    effect_a = q2_scale(F(1, 2), q2_add(identity2, q2_scale(sign_a, alice[x])))
    effect_b = q2_scale(F(1, 2), q2_add(identity2, q2_scale(sign_b, bob[y])))
    joint_effect = q2_kron(effect_a, effect_b)
    return q2_trace(q2_mat_mul(bell_state_density_q2(), joint_effect))


def bell_marginal_a(x: int, y: int) -> tuple[Qsqrt2, Qsqrt2]:
    return tuple(
        sum((bell_probability(x, y, a, b) for b in (0, 1)), qsqrt2(0))
        for a in (0, 1)
    )


def bell_marginal_b(x: int, y: int) -> tuple[Qsqrt2, Qsqrt2]:
    return tuple(
        sum((bell_probability(x, y, a, b) for a in (0, 1)), qsqrt2(0))
        for b in (0, 1)
    )


def bell_correlator(x: int, y: int) -> Qsqrt2:
    return sum((
        F((-1) ** (a + b)) * bell_probability(x, y, a, b)
        for a, b in product((0, 1), repeat=2)
    ), qsqrt2(0))


def bell_chsh_value() -> Qsqrt2:
    return (
        bell_correlator(0, 0)
        + bell_correlator(0, 1)
        + bell_correlator(1, 0)
        - bell_correlator(1, 1)
    )


def bell_chsh_witness() -> dict:
    """Return exact state, probabilities, correlators and invariance checks."""
    probabilities = {
        f"{x}{y}": {
            f"{a}{b}": str(bell_probability(x, y, a, b))
            for a, b in product((0, 1), repeat=2)
        }
        for x, y in product((0, 1), repeat=2)
    }
    no_signalling = all(
        bell_marginal_a(x, 0) == bell_marginal_a(x, 1)
        for x in (0, 1)
    ) and all(
        bell_marginal_b(0, y) == bell_marginal_b(1, y)
        for y in (0, 1)
    )
    correlations = {
        f"{x}{y}": str(bell_correlator(x, y))
        for x, y in product((0, 1), repeat=2)
    }
    alice, bob = bell_observables_q2()
    eye = q2_identity(2)
    involutions = all(
        q2_mat_mul(op, op) == eye for op in alice + bob
    )
    normalized = all(
        sum((bell_probability(x, y, a, b) for a, b in product((0, 1), repeat=2)), qsqrt2(0))
        == qsqrt2(1)
        for x, y in product((0, 1), repeat=2)
    )
    return {
        "state": "Bell_phi_plus = (|00>+|11>)/sqrt(2)",
        "alice_observables": ["Z", "X"],
        "bob_observables": ["(Z+X)/sqrt(2)", "(Z-X)/sqrt(2)"],
        "all_observables_square_to_identity": involutions,
        "probabilities": probabilities,
        "normalized_for_every_setting_pair": normalized,
        "no_signalling": no_signalling,
        "correlators": correlations,
        "chsh": str(bell_chsh_value()),
        "saturates_tsirelson_bound": bell_chsh_value() == Qsqrt2(F(0), F(2)),
    }


def tsirelson_bound_contract() -> dict:
    return {
        "operator_identity": "S^2 = 4 I - [A0,A1] tensor [B0,B1]",
        "assumptions": [
            "A0,A1,B0,B1 are Hermitian",
            "A0^2=A1^2=B0^2=B1^2=I",
            "Alice and Bob observables act on separate tensor factors",
        ],
        "norm_step": "||[A0,A1]|| <= 2 and ||[B0,B1]|| <= 2",
        "conclusion": "||S||^2 <= 8, hence |CHSH| <= 2*sqrt(2)",
        "attained_by": "the exact Bell_phi_plus witness in this reference kernel",
        "claim_ceiling": "algebraic finite-dimensional operator-norm derivation; the physical model class remains an explicit assumption",
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run_reference(), indent=2, sort_keys=True))
