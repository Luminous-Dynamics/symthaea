#!/usr/bin/env python3
"""Exact-rational proof-carrying certificates for finite Markov trace kernels.

This is a small, dependency-free reference checker. It is not a Lean proof and
its SHA-256 envelope is an integrity binding, not a signature or trust anchor.
"""
from __future__ import annotations

from fractions import Fraction
from hashlib import sha256
import json
from typing import Any, Sequence

PROTOCOL = "mda.markov-trace-certificate.v1"
MAX_STATES = 12
MAX_BITS = 256
MAX_RATIONAL_CHARS = 256
MAX_TRANSIENCE_POWER = 256


class CertificateError(ValueError):
    """Malformed problem, certificate, or failed exact verification."""


def qparse(value: Any) -> Fraction:
    if not isinstance(value, str):
        raise CertificateError("rational values must be canonical strings")
    if len(value) > MAX_RATIONAL_CHARS:
        raise CertificateError("rational token exceeds configured length limit")
    try:
        q = Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise CertificateError(f"invalid rational: {value!r}") from exc
    if qformat(q) != value:
        raise CertificateError(f"noncanonical rational: {value!r}")
    if abs(q.numerator).bit_length() > MAX_BITS or q.denominator.bit_length() > MAX_BITS:
        raise CertificateError("rational exceeds configured bit-length limit")
    return q


def qformat(q: Fraction) -> str:
    return str(q.numerator) if q.denominator == 1 else f"{q.numerator}/{q.denominator}"


def canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def digest(obj: Any) -> str:
    return sha256(canonical_json(obj)).hexdigest()


def zeros(r: int, c: int) -> list[list[Fraction]]:
    return [[Fraction(0) for _ in range(c)] for _ in range(r)]


def eye(n: int) -> list[list[Fraction]]:
    out = zeros(n, n)
    for i in range(n):
        out[i][i] = Fraction(1)
    return out


def matmul(a: Sequence[Sequence[Fraction]], b: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    if not a:
        return []
    inner = len(a[0])
    if inner != len(b):
        raise CertificateError("matrix multiplication dimension mismatch")
    cols = len(b[0]) if b else 0
    if any(len(row) != inner for row in a) or any(len(row) != cols for row in b):
        raise CertificateError("ragged matrix")
    return [[sum((a[i][k] * b[k][j] for k in range(inner)), Fraction(0))
             for j in range(cols)] for i in range(len(a))]


def matadd(a: Sequence[Sequence[Fraction]], b: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    if len(a) != len(b) or any(len(x) != len(y) for x, y in zip(a, b)):
        raise CertificateError("matrix addition dimension mismatch")
    return [[x + y for x, y in zip(ar, br)] for ar, br in zip(a, b)]


def matsub(a: Sequence[Sequence[Fraction]], b: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    if len(a) != len(b) or any(len(x) != len(y) for x, y in zip(a, b)):
        raise CertificateError("matrix subtraction dimension mismatch")
    return [[x - y for x, y in zip(ar, br)] for ar, br in zip(a, b)]


def select(a: Sequence[Sequence[Fraction]], rows: Sequence[int], cols: Sequence[int]) -> list[list[Fraction]]:
    return [[a[i][j] for j in cols] for i in rows]


def gauss_jordan_inverse(a: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    n = len(a)
    if any(len(row) != n for row in a):
        raise CertificateError("inverse requires a square matrix")
    aug = [list(row) + eye(n)[i] for i, row in enumerate(a)]
    for col in range(n):
        pivot = next((r for r in range(col, n) if aug[r][col] != 0), None)
        if pivot is None:
            raise CertificateError("singular hidden block: inverse does not exist")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        scale = aug[col][col]
        aug[col] = [x / scale for x in aug[col]]
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor:
                aug[r] = [x - factor * y for x, y in zip(aug[r], aug[col])]
    return [row[n:] for row in aug]


def parse_problem(problem: dict[str, Any]) -> tuple[list[list[Fraction]], list[int], list[int]]:
    if set(problem) != {"schema_version", "transition", "visible"}:
        raise CertificateError("problem has unknown or missing fields")
    if problem["schema_version"] != "mda.markov-trace-problem.v1":
        raise CertificateError("unsupported problem schema")
    raw = problem["transition"]
    if not isinstance(raw, list) or not raw or len(raw) > MAX_STATES:
        raise CertificateError("transition matrix must have 1..MAX_STATES rows")
    n = len(raw)
    if any(not isinstance(row, list) or len(row) != n for row in raw):
        raise CertificateError("transition matrix must be square")
    p = [[qparse(x) for x in row] for row in raw]
    for i, row in enumerate(p):
        if any(x < 0 for x in row):
            raise CertificateError(f"negative transition probability in row {i}")
        if sum(row, Fraction(0)) != 1:
            raise CertificateError(f"row {i} is not exactly stochastic")
    visible = problem["visible"]
    if (not isinstance(visible, list) or not visible or
        any(type(i) is not int or not (0 <= i < n) for i in visible) or
        len(set(visible)) != len(visible)):
        raise CertificateError("visible must be a nonempty list of unique valid indices")
    hidden = [i for i in range(n) if i not in set(visible)]
    return p, visible, hidden


def _encoded_matrix(a: Sequence[Sequence[Fraction]]) -> list[list[str]]:
    return [[qformat(x) for x in row] for row in a]


def _encoded_vector(v: Sequence[Fraction]) -> list[str]:
    return [qformat(x) for x in v]


def _parse_matrix(obj: Any, rows: int, cols: int, name: str) -> list[list[Fraction]]:
    if not isinstance(obj, list) or len(obj) != rows:
        raise CertificateError(f"{name}: wrong row count")
    if any(not isinstance(row, list) or len(row) != cols for row in obj):
        raise CertificateError(f"{name}: wrong column count")
    return [[qparse(x) for x in row] for row in obj]


def _parse_vector(obj: Any, size: int, name: str) -> list[Fraction]:
    if not isinstance(obj, list) or len(obj) != size:
        raise CertificateError(f"{name}: wrong vector length")
    return [qparse(x) for x in obj]


def matrix_power(a: Sequence[Sequence[Fraction]], exponent: int) -> list[list[Fraction]]:
    if exponent < 0:
        raise CertificateError("negative matrix power is unsupported")
    n = len(a)
    out = eye(n)
    base = [list(row) for row in a]
    e = exponent
    while e:
        if e & 1:
            out = matmul(out, base)
        e >>= 1
        if e:
            base = matmul(base, base)
    return out


def transient_power_witness(a: Sequence[Sequence[Fraction]], max_power: int = 64) -> int | None:
    """Return N when A>=0 and every row sum of A^N is <1, else None."""
    n = len(a)
    if any(len(row) != n for row in a) or any(x < 0 for row in a for x in row):
        return None
    power = eye(n)
    for exponent in range(1, max_power + 1):
        power = matmul(power, a)
        if all(sum(row, Fraction(0)) < 1 for row in power):
            return exponent
    return None


def build_certificate(problem: dict[str, Any]) -> dict[str, Any]:
    """Build a candidate certificate. The verifier does not trust this routine."""
    p, w, h = parse_problem(problem)
    pww, pwh, phw, phh = select(p, w, w), select(p, w, h), select(p, h, w), select(p, h, h)
    m = matsub(eye(len(h)), phh)
    y = gauss_jordan_inverse(m) if h else []
    transience_power = transient_power_witness(phh, MAX_TRANSIENCE_POWER) if h else 0
    if h and transience_power is None:
        raise CertificateError("no finite-power transience witness found within configured cap")
    hidden_exit = [sum(row, Fraction(0)) for row in matmul(y, [[Fraction(1)] for _ in h])] if h else []
    if h:
        k = matadd(pww, matmul(matmul(pwh, y), phw))
        y2 = matmul(y, y)
        first_moment = matadd(pww, matmul(matmul(pwh, matadd(y, y2)), phw))
    else:
        k = [row[:] for row in pww]
        first_moment = [row[:] for row in pww]
    expected_return = [sum(row, Fraction(0)) for row in first_moment]
    return {
        "hidden": h,
        "transience_power": transience_power,
        "inverse_witness": _encoded_matrix(y),
        "hidden_exit_steps": _encoded_vector(hidden_exit),
        "trace_kernel": _encoded_matrix(k),
        "first_moment_kernel": _encoded_matrix(first_moment),
        "expected_return_steps": _encoded_vector(expected_return),
    }


def make_envelope(problem: dict[str, Any], certificate: dict[str, Any]) -> dict[str, Any]:
    _p, _w, hidden = parse_problem(problem)
    supplied_hidden = certificate.get("hidden") if isinstance(certificate, dict) else None
    if (not isinstance(supplied_hidden, list) or
        any(type(i) is not int for i in supplied_hidden) or supplied_hidden != hidden):
        raise CertificateError("certificate hidden partition mismatch")
    unsigned = {
        "protocol": PROTOCOL,
        "problem_sha256": digest(problem),
        "certificate": certificate,
    }
    return {**unsigned, "certificate_sha256": digest(unsigned)}


def verify_envelope(problem: dict[str, Any], envelope: dict[str, Any]) -> dict[str, Any]:
    if set(envelope) != {"protocol", "problem_sha256", "certificate", "certificate_sha256"}:
        raise CertificateError("envelope has unknown or missing fields")
    if envelope["protocol"] != PROTOCOL:
        raise CertificateError("unsupported certificate protocol")
    if envelope["problem_sha256"] != digest(problem):
        raise CertificateError("problem digest mismatch")
    unsigned = {k: envelope[k] for k in ("protocol", "problem_sha256", "certificate")}
    if envelope["certificate_sha256"] != digest(unsigned):
        raise CertificateError("certificate digest mismatch")
    p, w, h = parse_problem(problem)
    cert = envelope["certificate"]
    required = {"hidden", "transience_power", "inverse_witness", "hidden_exit_steps", "trace_kernel",
                "first_moment_kernel", "expected_return_steps"}
    if not isinstance(cert, dict) or set(cert) != required:
        raise CertificateError("certificate has unknown or missing fields")
    if (not isinstance(cert["hidden"], list) or
        any(type(i) is not int for i in cert["hidden"]) or cert["hidden"] != h):
        raise CertificateError("certificate hidden partition mismatch")

    n, nw, nh = len(p), len(w), len(h)
    pww, pwh, phw, phh = select(p, w, w), select(p, w, h), select(p, h, w), select(p, h, h)
    m = matsub(eye(nh), phh)
    transience_power = cert["transience_power"]
    if type(transience_power) is not int:
        raise CertificateError("transience_power must be an integer")
    if nh == 0:
        if transience_power != 0:
            raise CertificateError("empty hidden block requires transience_power=0")
    else:
        if not 1 <= transience_power <= MAX_TRANSIENCE_POWER:
            raise CertificateError("transience_power outside configured bounds")
        q_power = matrix_power(phh, transience_power)
        if any(sum(row, Fraction(0)) >= 1 for row in q_power):
            raise CertificateError("finite-power transience witness failed")
    y = _parse_matrix(cert["inverse_witness"], nh, nh, "inverse_witness")
    if matmul(m, y) != eye(nh) or matmul(y, m) != eye(nh):
        raise CertificateError("inverse witness failed left/right identity")
    if any(x < 0 for row in y for x in row):
        raise CertificateError("transient hidden-block inverse witness must be nonnegative")

    hvec = _parse_vector(cert["hidden_exit_steps"], nh, "hidden_exit_steps")
    if matmul(m, [[x] for x in hvec]) != [[Fraction(1)] for _ in h]:
        raise CertificateError("hidden exit-step witness does not solve (I-Q)h=1")
    if any(x <= 0 for x in hvec):
        raise CertificateError("hidden exit-step values must be positive")

    k = _parse_matrix(cert["trace_kernel"], nw, nw, "trace_kernel")
    expected_k = (matadd(pww, matmul(matmul(pwh, y), phw)) if nh
                  else [row[:] for row in pww])
    if k != expected_k:
        raise CertificateError("trace kernel identity failed")
    if any(x < 0 for row in k for x in row):
        raise CertificateError("trace kernel contains negative probability")
    if any(sum(row, Fraction(0)) != 1 for row in k):
        raise CertificateError("trace kernel is not exactly row-stochastic")

    fm = _parse_matrix(cert["first_moment_kernel"], nw, nw, "first_moment_kernel")
    if nh:
        y2 = matmul(y, y)
        expected_fm = matadd(pww, matmul(matmul(pwh, matadd(y, y2)), phw))
    else:
        expected_fm = [row[:] for row in pww]
    if fm != expected_fm:
        raise CertificateError("first-moment generating-function derivative identity failed")
    if any(x < 0 for row in fm for x in row):
        raise CertificateError("first-moment kernel contains negative entries")
    expected_t = _parse_vector(cert["expected_return_steps"], nw, "expected_return_steps")
    if expected_t != [sum(row, Fraction(0)) for row in fm]:
        raise CertificateError("expected return times do not equal first-moment row sums")
    return {
        "verified": True,
        "states": n,
        "visible_states": nw,
        "hidden_states": nh,
        "trace_kernel": _encoded_matrix(k),
        "first_moment_kernel": _encoded_matrix(fm),
        "expected_return_steps": _encoded_vector(expected_t),
        "problem_sha256": envelope["problem_sha256"],
        "certificate_sha256": envelope["certificate_sha256"],
    }


def trace_data(problem: dict[str, Any]) -> tuple[list[list[Fraction]], list[list[Fraction]], list[Fraction]]:
    """Compute exact K, first-moment M and row expected durations (reference only)."""
    cert = build_certificate(problem)
    p, w, _h = parse_problem(problem)
    return (
        _parse_matrix(cert["trace_kernel"], len(w), len(w), "trace_kernel"),
        _parse_matrix(cert["first_moment_kernel"], len(w), len(w), "first_moment_kernel"),
        _parse_vector(cert["expected_return_steps"], len(w), "expected_return_steps"),
    )


def induced_problem(p: Sequence[Sequence[Fraction]], visible: Sequence[int]) -> dict[str, Any]:
    return {
        "schema_version": "mda.markov-trace-problem.v1",
        "transition": _encoded_matrix(p),
        "visible": list(visible),
    }


def schur_hidden_block(a: Sequence[Sequence[Fraction]], e: Sequence[Sequence[Fraction]],
                       c: Sequence[Sequence[Fraction]], d: Sequence[Sequence[Fraction]]) -> list[list[Fraction]]:
    """D + C(I-A)^-1 E, with exact arithmetic and explicit transient check."""
    n1 = len(a)
    if transient_power_witness(a) is None:
        raise CertificateError("first hidden block is not transient within configured search")
    y = gauss_jordan_inverse(matsub(eye(n1), a))
    return matadd(d, matmul(matmul(c, y), e))


def nested_first_moment(
    k: Sequence[Sequence[Fraction]],
    m: Sequence[Sequence[Fraction]],
    outer_visible: Sequence[int],
) -> tuple[list[list[Fraction]], list[list[Fraction]]]:
    """Compose a Markov-renewal kernel and its first moment through hidden states.

    If K_ij is the probability of the next inner-visible state and M_ij is
    E[T * 1{next=j}], then the composed pair is obtained by differentiating the
    matrix-valued PGF Schur complement.
    """
    u = list(outer_visible)
    j = [i for i in range(len(k)) if i not in set(u)]
    a, b, c, q = select(k, u, u), select(k, u, j), select(k, j, u), select(k, j, j)
    ma, mb, mc, mq = select(m, u, u), select(m, u, j), select(m, j, u), select(m, j, j)
    y = gauss_jordan_inverse(matsub(eye(len(j)), q)) if j else []
    if not j:
        return [row[:] for row in a], [row[:] for row in ma]
    out_k = matadd(a, matmul(b, matmul(y, c)))
    # d/dz [A(z)+B(z)(I-Q(z))^-1 C(z)] at z=1.
    # M = Ma + Mb Y C + B Y Mq Y C + B Y Mc.
    t1 = matmul(mb, matmul(y, c))
    t2 = matmul(b, matmul(y, matmul(mq, matmul(y, c))))
    t3 = matmul(b, matmul(y, mc))
    out_m = matadd(matadd(matadd(ma, t1), t2), t3)
    return out_k, out_m
