#!/usr/bin/env python3
"""Exact-rational independent oracle for the RTL Lab v0.1 fixtures."""
from fractions import Fraction


def solve(a, b):
    """Solve A X = B over Fractions using Gauss-Jordan elimination."""
    a = [row[:] for row in a]
    b = [row[:] for row in b]
    n = len(a)
    for col in range(n):
        pivot = next((r for r in range(col, n) if a[r][col] != 0), None)
        if pivot is None:
            raise ValueError("singular hidden block")
        a[col], a[pivot] = a[pivot], a[col]
        b[col], b[pivot] = b[pivot], b[col]
        divisor = a[col][col]
        a[col] = [value / divisor for value in a[col]]
        b[col] = [value / divisor for value in b[col]]
        for row in range(n):
            if row == col:
                continue
            factor = a[row][col]
            a[row] = [x - factor * y for x, y in zip(a[row], a[col])]
            b[row] = [x - factor * y for x, y in zip(b[row], b[col])]
    return b


def trace(kernel, visible):
    visible = list(visible)
    hidden = [i for i in range(len(kernel)) if i not in visible]
    if not hidden:
        return [[kernel[i][j] for j in visible] for i in visible]

    a = [[kernel[i][j] for j in visible] for i in visible]
    b = [[kernel[i][j] for j in hidden] for i in visible]
    c = [[kernel[i][j] for j in hidden] for i in hidden]
    d = [[kernel[i][j] for j in visible] for i in hidden]
    system = [
        [Fraction(i == j) - c[i][j] for j in range(len(hidden))]
        for i in range(len(hidden))
    ]
    x = solve(system, d)
    return [
        [
            a[i][j] + sum(b[i][k] * x[k][j] for k in range(len(hidden)))
            for j in range(len(visible))
        ]
        for i in range(len(visible))
    ]


def check_rows_stochastic(matrix):
    assert all(sum(row) == 1 for row in matrix)
    assert all(0 <= value <= 1 for row in matrix for value in row)


def main():
    q = [
        [Fraction(1, 2), Fraction(1, 4), Fraction(1, 4)],
        [Fraction(1, 4), Fraction(3, 4), Fraction(0)],
        [Fraction(1, 3), Fraction(2, 3), Fraction(0)],
    ]
    expected = {
        (0, 1): [[Fraction(7, 12), Fraction(5, 12)], [Fraction(1, 4), Fraction(3, 4)]],
        (0, 2): [[Fraction(3, 4), Fraction(1, 4)], [Fraction(1), Fraction(0)]],
        (1, 2): [[Fraction(7, 8), Fraction(1, 8)], [Fraction(5, 6), Fraction(1, 6)]],
    }
    for window, reference in expected.items():
        actual = trace(q, window)
        assert actual == reference, (window, actual, reference)
        check_rows_stochastic(actual)

    # Trace-tower property on a separate, fully positive four-state chain.
    p = [
        [Fraction(40, 100), Fraction(20, 100), Fraction(10, 100), Fraction(30, 100)],
        [Fraction(10, 100), Fraction(50, 100), Fraction(20, 100), Fraction(20, 100)],
        [Fraction(20, 100), Fraction(10, 100), Fraction(40, 100), Fraction(30, 100)],
        [Fraction(1, 4)] * 4,
    ]
    nested = trace(trace(p, [0, 1, 2]), [0, 1])
    direct = trace(p, [0, 1])
    assert nested == direct, (nested, direct)

    # Source-audit fixture: recompute the displayed 2025 PDF RGB matrix.
    q_2025 = [
        [Fraction(1, 5), Fraction(3, 10), Fraction(1, 2)],
        [Fraction(1, 2), Fraction(1, 10), Fraction(2, 5)],
        [Fraction(2, 5), Fraction(1, 2), Fraction(1, 10)],
    ]
    printed_input_recomputed = trace(q_2025, [0, 1])
    expected_from_formula = [
        [Fraction(19, 45), Fraction(26, 45)],
        [Fraction(61, 90), Fraction(29, 90)],
    ]
    assert printed_input_recomputed == expected_from_formula

    print("PASS: all 3 exact-rational 2026 color-chain traces")
    print("PASS: row stochasticity and non-negativity for canonical traces")
    print("PASS: nested trace equals direct trace (exact rational arithmetic)")
    print("PASS: 2025 printed-input source audit recomputation")
    print("2025 printed-input red/green trace:", printed_input_recomputed)


if __name__ == "__main__":
    main()
