#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Finite-cone causal-link equation audit; this does not simulate sprinklings."""
from __future__ import annotations
import argparse, hashlib, json, math
from pathlib import Path
from typing import Callable

PUBLISHED = {1: (0.8332, 10.257), 2: (0.7290, 130.60), 3: (0.6807, 651.42)}

def adaptive_simpson(f: Callable[[float], float], a: float, b: float,
                     tol: float = 2e-11, depth: int = 28) -> float:
    if not (math.isfinite(a) and math.isfinite(b)) or b < a:
        raise ValueError("invalid integration interval")
    if a == b:
        return 0.0
    def s(fa, fm, fb, width):
        return width * (fa + 4.0 * fm + fb) / 6.0
    fa, fb = f(a), f(b)
    m = (a + b) / 2.0
    fm = f(m)
    whole = s(fa, fm, fb, b - a)
    def rec(l, r, fl, fmid, fr, est, budget, left):
        c = (l + r) / 2.0
        q1, q3 = (l + c) / 2.0, (c + r) / 2.0
        f1, f3 = f(q1), f(q3)
        le, ri = s(fl, f1, fmid, c - l), s(fmid, f3, fr, r - c)
        new, delta = le + ri, le + ri - est
        if left <= 0 or abs(delta) <= 15.0 * budget:
            return new + delta / 15.0
        return rec(l, c, fl, f1, fmid, le, budget / 2.0, left - 1) + rec(
            c, r, fmid, f3, fr, ri, budget / 2.0, left - 1
        )
    return rec(a, b, fa, fm, fb, whole, tol, depth)

def integrate_scaled(f: Callable[[float], float], upper: float) -> float:
    if upper <= 0.0:
        return 0.0
    cuts = [0.0] + [x for x in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0) if x < upper] + [upper]
    return sum(adaptive_simpson(f, l, r) for l, r in zip(cuts[:-1], cuts[1:]))

def omega(d: int) -> float:
    if d not in (1, 2, 3):
        raise ValueError("d must be 1, 2 or 3")
    return 2.0 * math.pi ** (d / 2.0) / math.gamma(d / 2.0)

def v_d(d: int) -> float:
    if d not in (1, 2, 3):
        raise ValueError("d must be 1, 2 or 3")
    return 2.0 / (d * (d + 1) * math.gamma(d / 2.0)) * (math.pi / 4.0) ** (d / 2.0)

def hyp_ball_reduced(d: int, chi: float) -> float:
    if chi < 0:
        raise ValueError("chi must be nonnegative")
    if d == 1:
        return chi
    if d == 2:
        return math.cosh(chi) - 1.0
    if d == 3:
        if chi < 1e-3:
            c2 = chi * chi
            return chi**3 * (1.0 / 3.0 + c2 * (1.0 / 15.0 + c2 * (2.0 / 315.0)))
        return 0.5 * (math.sinh(chi) * math.cosh(chi) - chi)
    raise ValueError("d must be 1, 2 or 3")

def mean_tau_milne(d: int, rho: float, T: float) -> float:
    if rho <= 0 or T <= 0:
        raise ValueError("rho,T must be positive")
    scale = (rho * v_d(d)) ** (1.0 / (d + 1))
    ht = scale * T
    def w(h):
        if h <= 0.0 or h >= ht:
            return 0.0
        chi = math.acosh(ht / h)
        return h**d * math.exp(-(h ** (d + 1))) * hyp_ball_reduced(d, chi)
    z = integrate_scaled(w, ht)
    if z <= 0.0:
        raise ArithmeticError("zero normalization")
    return integrate_scaled(lambda h: h * w(h), ht) / z

def radial_slice(d: int, tau: float, T: float) -> float:
    if tau <= 0.0 or tau >= T:
        return 0.0
    if d == 1:
        return tau * math.acosh(T / tau)
    if d == 2:
        return tau * (T - tau)
    if d == 3:
        return tau**3 * hyp_ball_reduced(3, math.acosh(T / tau))
    raise ValueError("d must be 1, 2 or 3")

def mean_tau_cartesian(d: int, rho: float, T: float) -> float:
    if rho <= 0 or T <= 0:
        raise ValueError("rho,T must be positive")
    scale = (rho * v_d(d)) ** (1.0 / (d + 1))
    ht = scale * T
    def w(h):
        if h <= 0.0 or h >= ht:
            return 0.0
        return radial_slice(d, h / scale, T) * math.exp(-(h ** (d + 1)))
    z = integrate_scaled(w, ht)
    if z <= 0.0:
        raise ArithmeticError("zero normalization")
    return integrate_scaled(lambda h: h * w(h), ht) / z

def expected_root_degree(d: int, rho: float, T: float) -> float:
    if rho <= 0 or T <= 0:
        raise ValueError("rho,T must be positive")
    scale = (rho * v_d(d)) ** (1.0 / (d + 1))
    ht = scale * T
    om = omega(d)
    def integrand(h):
        if h <= 0.0 or h >= ht:
            return 0.0
        tau = h / scale
        return rho * om / scale * radial_slice(d, tau, T) * math.exp(-(h ** (d + 1)))
    return integrate_scaled(integrand, ht)

def run(rho=128000.0, T=1.0):
    rows = []
    for d in (1, 2, 3):
        a = mean_tau_milne(d, rho, T)
        b = mean_tau_cartesian(d, rho, T)
        degree = expected_root_degree(d, rho, T)
        pub_tau, pub_degree = PUBLISHED[d]
        rows.append({
            "d": d, "spacetime_dimension": f"{d}+1", "rho": rho, "T": T,
            "v_d": v_d(d), "hat_T": T * (rho * v_d(d)) ** (1.0 / (d + 1)),
            "mean_hat_tau_milne": a, "mean_hat_tau_cartesian": b,
            "coordinate_path_abs_difference": abs(a - b),
            "published_table_mean_hat_tau_theory": pub_tau,
            "mean_hat_tau_relative_difference_percent": 100.0 * (a / pub_tau - 1.0),
            "eq9_expected_root_link_degree_cartesian": degree,
            "published_table_mean_degree_theory": pub_degree,
            "mean_degree_relative_difference_percent": 100.0 * (degree / pub_degree - 1.0),
            "status": "UNRESOLVED_TABLE_RECONCILIATION",
        })
    return {
        "suite": "CAUSAL-LINK-BIAS-EQ-AUDIT-001", "version": "0.1.0",
        "primary_label": "FINITE_CHECK", "rho": rho, "T": T,
        "methods": ["Eq17 Milne/hyperbolic-volume quadrature", "Eq9 Cartesian radial-slice quadrature"],
        "results": rows,
        "limitations": [
            "No Poisson Monte Carlo at paper parameters.",
            "No asymptotic limit is established.",
            "The root-degree discrepancy is a formula-audit lead, not independently Monte-Carlo-confirmed.",
            "Floating-point adaptive quadrature is not an interval-arithmetic proof.",
        ],
        "interpretation": "Coordinate formulations agree with one another; mismatches with Table I remain unresolved.",
        "table_disposition": "UNRESOLVED_TABLE_RECONCILIATION",
    }

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rho", type=float, default=128000.0)
    p.add_argument("--T", type=float, default=1.0)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = run(args.rho, args.T)
    result["source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    payload = json.dumps(result, sort_keys=True, separators=(",", ":")).encode()
    result["result_sha256"] = hashlib.sha256(payload).hexdigest()
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
