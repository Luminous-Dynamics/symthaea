# PEI-041: Claim-Scoped Numerical Verification v0.1

**Status:** Research implementation on a topic branch.  
**Canonical crate:** crates/bridges/symthaea-sim-bridge.

## Purpose

PEI-041 adds a numerical-verification layer to the existing solver-neutral simulation bridge. It does not add another solver, duplicate the engineering facade, or replace the Engineering Trust Kit (ETK).

The bridge already distinguishes DryRun from ExternalSolver execution and retains backend, solver version, input digest, output digest, and parser version. PEI-041 binds verification reports to those exact fields and to one intended-use scope.

## Independent evidence dimensions

1. **Code verification:** evidence that the numerical implementation is correct for the declared method (for example, manufactured solutions, analytic limits, or implementation regression tests).
2. **Solution verification:** evidence about numerical error in this calculation (for example, grid/time refinement, iterative residuals, conservation, stability, or positivity).
3. **Physical validation:** comparison of model predictions with relevant physical observations and measurement uncertainty.
4. **Uncertainty characterization:** calibration and propagation of input, numerical, parameter, and model-form uncertainties relevant to the claim.
5. **Intended-use assessment:** applicability to the operating regime, geometry, configuration, and decision for which the model is being used.

No weighted or averaged credibility score is produced. A required failed dimension yields Contradicted; a missing, unrun, or incomplete required dimension yields Unresolved. Only dimensions explicitly required by a qualification profile participate in that profile's decision.

## Exact binding

A numerical verification report is bound to the simulation request identifier, backend name, solver version, rendered-input digest, raw-output digest, parser version, intended-use identifier, and validity-domain digest.

Changing any bound solver-run field invalidates reuse of the report. Passing and failing checks both require an immutable evidence reference. Dry-run or legacy/unknown results cannot be promoted into numerical verification evidence.

## Three-grid GCI helper

The initial helper is intentionally narrow. It accepts exactly three systematically refined mesh levels, from coarse to fine, with approximately equal refinement ratios and monotonic non-zero successive differences in one scalar quantity of interest.

For coarse, medium, and fine results \(Q_3,Q_2,Q_1\), and a uniform refinement ratio \(r\), it estimates observed order:

\[
p = \frac{\ln |(Q_3-Q_2)/(Q_2-Q_1)|}{\ln r}.
\]

The fine-grid GCI percentage is:

\[
GCI_{21} = 100 F_s \frac{|Q_2-Q_1|/S}{r^p-1},
\]

where \(F_s\) is the caller-supplied safety factor and \(S\) is an explicit positive normalization scale in the same units as the QoI.

The helper also returns the medium-grid GCI and an asymptotic-range ratio. The caller must justify S, Fs, the refinement strategy, and the scalar QoI.

The helper rejects anything other than three grid levels; non-finite or non-positive spacing; grids not ordered coarse-to-fine; non-uniform refinement; non-finite QoIs; non-monotonic or zero successive differences; invalid normalization or safety factors; and non-finite derived results.

It is not appropriate for field-error norms, oscillatory convergence, arbitrary unstructured non-systematic refinement, or cases where the discretization/method changes between levels. A GCI result is **solution-verification evidence only**. It does not prove code correctness, physical validity, or deployment safety.

## Intended-use profiles

The profile determines which evidence dimensions are required. A numerical screening claim may require code and solution verification while explicitly omitting physical validation. A physical performance claim should require physical validation and an applicable intended-use assessment. The profile itself is a reviewable policy artifact and must not be silently broadened to make an incomplete report pass.

CompleteForDeclaredUse means only that all dimensions required by the specific profile passed for the exact solver run and validity domain. It is not an engineering release, safety approval, or actuation authorization.

## Trust boundary for profiles and evidence references

A QualificationProfile is a caller-supplied policy input. This module checks that
the profile is explicit, non-empty, duplicate-free, and exactly matches the
report's intended-use and validity-domain identifiers. It does not authenticate
who approved the profile, establish that the selected requirements are complete,
or grant the caller authority to define a lower assurance level. In production,
the profile must be obtained from the controlled requirements/authority path
(for example, ETK) and its approval/provenance must be verified before use.

An evidence_ref is an immutable locator supplied by the caller. This module
requires a non-empty locator for passed and failed checks, but does not fetch,
dereference, hash, sign, or independently validate the referenced artifact.
The evidence store / ETK admission path must perform those operations and bind
the resulting verified artifact receipt to the claim before a production
assurance decision is made.

## Scope and non-goals

PEI-041 does not decide which solver is physically correct; infer that two solvers are independent from different product names; prove model adequacy from convergence; turn a numerical report into physical test evidence; authorize deployment or equipment actuation; implement mesh generation, an external solver adapter, or FMI execution; or replace ETK's requirement/authority/evidence admission lifecycle.

## Qualification path

Run these checks in the repository:

    cargo fmt -p symthaea-sim-bridge -- --check
    cargo test -p symthaea-sim-bridge
    cargo clippy -p symthaea-sim-bridge --all-targets -- -D warnings

CI results must be inspected by exact commit SHA. Queued, skipped, or missing checks are not passes.

## Research alignment

PEI-041 is designed to be compatible with the separation between code verification, solution verification, and physical validation in NASA-STD-7009B and its 2026 implementation handbook. Its risk-sensitive intended-use scope is also consistent with NIST AMS 100-85. It complements, rather than duplicates, recent SciML verification-and-validation recommendations and NO-CRED's profile-based credibility reporting.
