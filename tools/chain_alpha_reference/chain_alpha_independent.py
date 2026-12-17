#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Independent finite matrix reconstruction of Chain Theory's qutrit-qubit readout.

This implementation starts from matrix bases and the two exchange actions. It
does not import the author's enumerator, Lean file, or 172-row CSV. It is an
independent computational reconstruction of the published definitions, not an
independent justification that those definitions describe physical reality.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, localcontext
from itertools import combinations
from pathlib import Path
from typing import Iterable

SLOT_DIM = {1: 3, 2: 2, 3: 3, 4: 2}
READ_EXCHANGE = {1: 3, 3: 1, 2: 4, 4: 2}
# Slots 1 and 3 are the same shared qutrit; slots 2 and 4 are distinct qubits.
SLOT_QUDIT = {1: "Q", 3: "Q", 2: "q1", 4: "q2"}
LINK_EXCHANGE = {"Q": "Q", "q1": "q2", "q2": "q1"}
READ_END_DIMENSION = 3
MOVED_END_DIMENSION = 2

Matrix = tuple[tuple[int, ...], ...]
Monomial = tuple[tuple[int, int], ...]
Record = tuple[tuple[Monomial, int], ...]


def canonical_record(terms: Iterable[tuple[Monomial, int]]) -> Record:
    accum: Counter[Monomial] = Counter()
    for monomial, coefficient in terms:
        accum[tuple(sorted(monomial))] += coefficient
    return tuple(sorted((m, c) for m, c in accum.items() if c != 0))


def exchange_monomial(monomial: Monomial, exchange: dict[int, int] = READ_EXCHANGE) -> Monomial:
    return tuple(sorted((exchange[slot], index) for slot, index in monomial))


def exchange_record(record: Record, exchange: dict[int, int] = READ_EXCHANGE) -> Record:
    return canonical_record(
        (exchange_monomial(monomial, exchange), coefficient)
        for monomial, coefficient in record
    )


def negate_record(record: Record) -> Record:
    return tuple((monomial, -coefficient) for monomial, coefficient in record)


def orientation_free_record(record: Record) -> Record:
    """Canonicalize an eigenvector up to an irrelevant global sign."""
    if record and record[0][1] < 0:
        return negate_record(record)
    return record


def add_records(left: Record, right: Record, right_sign: int = 1) -> Record:
    return canonical_record(
        list(left) + [(monomial, right_sign * coefficient) for monomial, coefficient in right]
    )


def traceless_hermitian_basis(dimension: int) -> tuple[Matrix, ...]:
    """Integer real-symmetric / real-antisymmetric / diagonal traceless basis."""
    matrices: list[Matrix] = []
    for i in range(dimension):
        for j in range(i + 1, dimension):
            m = [[0] * dimension for _ in range(dimension)]
            m[i][j] = m[j][i] = 1
            matrices.append(tuple(tuple(row) for row in m))
    for i in range(dimension):
        for j in range(i + 1, dimension):
            m = [[0] * dimension for _ in range(dimension)]
            m[i][j], m[j][i] = 1, -1
            matrices.append(tuple(tuple(row) for row in m))
    for pivot in range(1, dimension):
        m = [[0] * dimension for _ in range(dimension)]
        for i in range(pivot):
            m[i][i] = 1
        m[pivot][pivot] = -pivot
        matrices.append(tuple(tuple(row) for row in m))
    assert len(matrices) == dimension * dimension - 1
    assert all(sum(matrix[i][i] for i in range(dimension)) == 0 for matrix in matrices)
    return tuple(matrices)


BASES = {d: traceless_hermitian_basis(d) for d in (2, 3)}


def matrix_product(left: Matrix, right: Matrix) -> Matrix:
    n = len(left)
    return tuple(
        tuple(sum(left[i][k] * right[k][j] for k in range(n)) for j in range(n))
        for i in range(n)
    )


def matrix_difference(left: Matrix, right: Matrix) -> Matrix:
    return tuple(
        tuple(left[i][j] - right[i][j] for j in range(len(left)))
        for i in range(len(left))
    )


def frobenius_pair(left: Matrix, right: Matrix) -> int:
    return sum(
        left[i][j] * right[i][j]
        for i in range(len(left))
        for j in range(len(left))
    )


def commutator_coefficients(dimension: int, left_index: int, right_index: int) -> tuple[tuple[int, int], ...]:
    """Expand [B_i, B_j] in the declared traceless basis using exact integer pairing."""
    basis = BASES[dimension]
    comm = matrix_difference(
        matrix_product(basis[left_index], basis[right_index]),
        matrix_product(basis[right_index], basis[left_index]),
    )
    coefficients: list[tuple[int, int]] = []
    for index, element in enumerate(basis):
        denominator = frobenius_pair(element, element)
        numerator = frobenius_pair(element, comm)
        if numerator:
            if numerator % denominator:
                raise ArithmeticError("commutator coefficient is not integral in the chosen basis")
            coefficients.append((index, numerator // denominator))
    reconstructed = tuple(
        tuple(
            sum(coefficient * basis[index][i][j] for index, coefficient in coefficients)
            for j in range(dimension)
        )
        for i in range(dimension)
    )
    if reconstructed != comm:
        raise ArithmeticError("commutator has a component outside the declared traceless basis")
    return tuple(coefficients)


@dataclass(frozen=True)
class RecordDescriptor:
    construction: str
    slot_family: str
    record: Record
    own_exchange_sign: int


def enumerate_product_records(
    product_order: Iterable[Monomial] | None = None,
    read_exchange: dict[int, int] = READ_EXCHANGE,
) -> tuple[RecordDescriptor, ...]:
    """Build products, then diagonalize each two-element read-exchange orbit."""
    products = list(product_order) if product_order is not None else [
        tuple(sorted(((left_slot, left_index), (right_slot, right_index))))
        for left_slot, right_slot in combinations(sorted(SLOT_DIM), 2)
        for left_index in range(SLOT_DIM[left_slot] ** 2 - 1)
        for right_index in range(SLOT_DIM[right_slot] ** 2 - 1)
    ]
    seen: set[Monomial] = set()
    records: list[RecordDescriptor] = []
    for product in products:
        if product in seen:
            continue
        image = exchange_monomial(product, read_exchange)
        seen.add(product)
        seen.add(image)
        same_end = SLOT_DIM[product[0][0]] == SLOT_DIM[product[1][0]]
        family = "same" if same_end else "mixed"
        base = canonical_record(((product, 1),))
        if image == product:
            records.append(RecordDescriptor("exchange-fixed", "same", base, +1))
        else:
            image_record = canonical_record(((image, 1),))
            records.append(
                RecordDescriptor("odd", family, add_records(base, image_record, -1), +1)
            )
            records.append(
                RecordDescriptor("even", family, add_records(base, image_record, +1), +1)
            )
    if len(seen) != len(products):
        raise ArithmeticError("product orbit enumeration failed to cover every raw product")
    return tuple(records)


def enumerate_commutator_records(
    read_exchange: dict[int, int] = READ_EXCHANGE,
) -> tuple[RecordDescriptor, ...]:
    """Build the three qubit commutators and select the exchange-odd difference."""
    basis_count = len(BASES[2])
    records: list[RecordDescriptor] = []
    for left_index, right_index in combinations(range(basis_count), 2):
        expansion = commutator_coefficients(2, left_index, right_index)
        first = canonical_record(
            ((((2, basis_index),), coefficient) for basis_index, coefficient in expansion)
        )
        second = canonical_record(
            ((((4, basis_index),), coefficient) for basis_index, coefficient in expansion)
        )
        record = add_records(first, second, -1)
        if exchange_record(record, read_exchange) != negate_record(record):
            raise ArithmeticError("qubit commutator difference is not exchange-odd")
        records.append(RecordDescriptor("commutator", "bracket", record, -1))
    return tuple(records)


def occupied_qudits(record: Record) -> frozenset[str]:
    first_monomial = record[0][0]
    return frozenset(SLOT_QUDIT[slot] for slot, _ in first_monomial)


def moves_under_link_exchange(
    record: Record, link_exchange: dict[str, str] = LINK_EXCHANGE
) -> bool:
    occupied = occupied_qudits(record)
    moved = frozenset(link_exchange[q] for q in occupied)
    return moved != occupied


def record_exchange_sign(record: Record, target_sign: int, exchange_image: Record | None) -> int:
    if exchange_image is None:
        return +1
    target = tuple((monomial, target_sign * coefficient) for monomial, coefficient in record)
    return -1 if exchange_image == target else +1


def classify_and_weight(
    descriptor: RecordDescriptor,
    read_exchange: dict[int, int] = READ_EXCHANGE,
    link_exchange: dict[str, str] = LINK_EXCHANGE,
    moved_end_dimension: int = MOVED_END_DIMENSION,
) -> dict:
    """Apply X at the read end and Y only when the link exchange moves a qudit."""
    record = descriptor.record
    target_sign = descriptor.own_exchange_sign
    x_image = (
        exchange_record(record, read_exchange)
        if descriptor.construction == "commutator" or descriptor.slot_family == "same"
        else None
    )
    sign_x = record_exchange_sign(record, target_sign, x_image)
    y_image = (
        exchange_record(record, read_exchange)
        if moves_under_link_exchange(record, link_exchange)
        else None
    )
    sign_y = record_exchange_sign(record, target_sign, y_image)
    k = (READ_END_DIMENSION if sign_x == -1 else 1) * (
        moved_end_dimension if sign_y == -1 else 1
    )
    return {
        "construction": descriptor.construction,
        "slot_family": descriptor.slot_family,
        "X": sign_x,
        "Y": sign_y,
        "k": k,
    }


def exact_decimal_value(weights: Counter[int], precision: int = 70) -> tuple[str, str]:
    denominator = 24 * 36 * 36
    with localcontext() as ctx:
        ctx.prec = precision
        radical_sum = (
            Decimal(weights[1])
            + Decimal(weights[2]) * Decimal(2).sqrt()
            + Decimal(weights[3]) * Decimal(3).sqrt()
            + Decimal(weights[6]) * Decimal(6).sqrt()
        )
        value = radical_sum / Decimal(denominator)
        inverse = Decimal(denominator) / radical_sum
        return format(value, "f"), format(inverse, "f")


def reconstruct(
    product_order: Iterable[Monomial] | None = None,
    read_exchange: dict[int, int] = READ_EXCHANGE,
    link_exchange: dict[str, str] = LINK_EXCHANGE,
    moved_end_dimension: int = MOVED_END_DIMENSION,
    include_commutators: bool = True,
) -> dict:
    product_order = tuple(product_order) if product_order is not None else None
    product_records = list(enumerate_product_records(product_order, read_exchange))
    product_eigenrecord_count = len(product_records)
    records = list(product_records)
    if include_commutators:
        records.extend(enumerate_commutator_records(read_exchange))
    records.sort(key=lambda r: (r.construction, r.slot_family, r.record))
    classified = [
        classify_and_weight(r, read_exchange, link_exchange, moved_end_dimension)
        for r in records
    ]
    weights = Counter(row["k"] for row in classified)
    sector_counts = Counter((row["X"], row["Y"]) for row in classified)
    product_count = sum(
        (SLOT_DIM[s1] ** 2 - 1) * (SLOT_DIM[s2] ** 2 - 1)
        for s1, s2 in combinations(sorted(SLOT_DIM), 2)
    )
    d_a, d_b = SLOT_DIM[1], SLOT_DIM[2]
    read_link_operator_dimension = (d_a * d_b) ** 2
    unread_link_traceless_dimension = (d_a**2 - 1) * (d_b**2 - 1)
    readout_dimension = (
        read_link_operator_dimension
        * read_link_operator_dimension
        * unread_link_traceless_dimension
    )
    value, inverse = exact_decimal_value(weights)
    record_payload = [
        {
            "construction": descriptor.construction,
            "slot_family": descriptor.slot_family,
            "own_exchange_sign": descriptor.own_exchange_sign,
            "record": [
                {"monomial": [list(item) for item in monomial], "coefficient": coefficient}
                for monomial, coefficient in orientation_free_record(descriptor.record)
            ],
            "classification": row,
        }
        for descriptor, row in zip(records, classified)
    ]
    record_digest = hashlib.sha256(
        json.dumps(record_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "product_terms": product_count,
        "product_eigenrecords": product_eigenrecord_count,
        "commutator_records": 3 if include_commutators else 0,
        "total_records": len(records),
        "weight_counts": {str(k): weights[k] for k in (1, 2, 3, 6)},
        "sector_counts": {
            f"X{sx:+d}_Y{sy:+d}": count
            for (sx, sy), count in sorted(sector_counts.items())
        },
        "readout_dimension": readout_dimension,
        "numerator_radical_coefficients": {
            "1": weights[1], "sqrt2": weights[2],
            "sqrt3": weights[3], "sqrt6": weights[6]
        },
        "alpha_candidate": value,
        "alpha_inverse_candidate": inverse,
        "record_sha256": record_digest,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = {
        "suite": "CHAIN_ALPHA_INDEPENDENT_MATRIX_RECONSTRUCTION",
        "version": "0.1.0",
        "source_repository": "https://github.com/physical-superintelligence/chain-theory",
        "source_commit": "a28db8998bce5bd5ef11195c05f13c86cd9dac5c",
        "method": "integer traceless matrices + orbit diagonalization + independent qudit-occupancy exchange",
        "claim_ceiling": (
            "Independent computational reconstruction of the author's finite definitions; "
            "not an independent proof that the definitions describe nature."
        ),
        "result": reconstruct(),
    }
    result["source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
