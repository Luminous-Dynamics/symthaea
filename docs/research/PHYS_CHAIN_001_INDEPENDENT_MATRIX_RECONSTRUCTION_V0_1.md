# PHYS-CHAIN-001 — independent matrix reconstruction of the qutrit-qubit readout

Date: 2026-12-17  
Evidence class: independent finite computation  
Disposition: arithmetic reconstruction agrees; physical interpretation remains unproven.

## Result

A new implementation constructs traceless integer matrix bases for d=2 and d=3, enumerates all two-slot products, diagonalizes the read-exchange orbits, generates the qubit commutator difference records from matrix multiplication, and independently classifies read and link exchange signs from occupied-qudit sets.

It reconstructs:
- 169 raw products;
- 169 product exchange-eigenrecords;
- 3 additional qubit-commutator records;
- 172 total records;
- readout dimension 31,104;
- sector counts 79, 48, 42, 3 for radicands 1, 2, 3, 6.

The exact expression is:

\[
\alpha_{\rm candidate} =
\frac{79+48\sqrt{2}+42\sqrt{3}+3\sqrt{6}}{31104}
\]

The independently computed inverse begins:

\[
137.0359991895661550291837440208668\ldots
\]

This matches the author's finite arithmetic. It is not an independent proof that the model definitions are forced by physics.

## Methodological independence

The implementation does not import the author's Python enumerator, Lean code, or record CSV. It builds integer matrix bases and computes commutators with exact integer matrix multiplication and Frobenius projection. It reconstructs the sum/difference eigenspaces via two-element orbits of the read-exchange permutation. The three commutator records are generated from the three pairs of the qubit traceless basis and checked to be exchange-odd.

The author CSV was used only after the independent reconstruction as an aggregate comparator; its class multiplicities match (odd/mixed 48, odd/same 31, even/mixed 48, even/same 31, fixed/same 11, commutator 3).

## Controls and validation

The local implementation suite contains 14 tests covering basis dimension/orthogonality, commutator expansion, record counts, exact radical coefficients, product-order invariance, basis-order invariance, and negative controls for removing the commutator clause, suppressing link movement, and invalidating read exchange. Local unittest and pytest each passed 14 tests; compileall passed.

A dedicated GitHub Actions workflow has been added to run the exact branch source and tests on PR #8922. Its run state is recorded separately; no CI pass is claimed until GitHub reports a successful run.

## Formalization and physical interpretation

The author repository pins Lean 4.35.0 and describes its Lean artifact as a finite kernel-checked computation. Its own README says the Lean file checks the computation from the stated definitions, while the definitions' physical justification and the Photon Conjecture are supplied by the paper rather than proved by Lean.

This environment has no lean, lake, rustc, or cargo executable. No Lean or Rust result is claimed.

The replication therefore confirms only this conditional statement:

> Given the specified axiom-derived definitions, slot assignments, exchange actions, readout rule and normalization, the finite combinatorics yield the stated radical expression.

It does not establish that these are the uniquely correct physical definitions, that the qutrit-qubit link is a photon, that the model derives QED/Standard Model dynamics, or that the candidate equals alpha(0).

## Highest-value follow-up work

1. Execute the pinned Lean artifact in Lean 4.35.0 and preserve stdout, toolchain digest and source digest.
2. Port the independent matrix reconstruction to Rust and compare records/sign sectors exactly.
3. Enumerate the full Supplement S9 alternative convention space, including interactions between choices rather than one-at-a-time variants.
4. Audit the read-cap bridge: distinguish the external decomposable-positive-map results from the model's operational interpretation of "readable".
5. Design a preregistered physical observable prediction outside the selection statistic; specify uncertainty, nuisance parameters and a result that would falsify the photon identification.
6. Compare the candidate and its uncertainty with contemporaneous determinations only after the prediction and selection procedure are frozen.

Until those gates are met, label the result a reproduced finite candidate, not a derivation of the fine-structure constant from established physics.
