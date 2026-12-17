# Chain Alpha independent matrix reconstruction

**Status:** independent finite computation reference, not an independent physical derivation.

This package reconstructs the qutrit-qubit candidate from the published finite definitions using an implementation that does not import or invoke the author's enumerate_records.py, Lean source, or 172-row CSV.

## Source snapshot

Author repository: https://github.com/physical-superintelligence/chain-theory  
Inspected commit: a28db8998bce5bd5ef11195c05f13c86cd9dac5c

Relevant source blobs:
- papers/alpha/anc/enumerate_records.py: 7dcd99644b6646841792c4724a7eed8edafbb038
- papers/alpha/anc/records.csv: ff67bf8bfe6643812d2543470a0aaef4b7eb3891
- papers/alpha/lean/ChainAlpha.lean: 08d8e371cc3cd3d9894f32f444679151ab3baf07
- Lean toolchain: leanprover/lean4:v4.35.0

## Independent construction

Slots are represented explicitly:
- slot 1: qutrit of read 1;
- slot 2: qubit of read 1;
- slot 3: qutrit of read 2;
- slot 4: qubit of read 2.

For each end dimension d, the implementation constructs d²−1 integer traceless Hermitian basis elements: real-symmetric off-diagonal elements, real-antisymmetric off-diagonal elements, and traceless diagonal elements. The basis matrices are multiplied directly to recover each qubit commutator, then expanded by exact Frobenius pairing.

The six raw two-slot product populations are:

| Slot pair | Product count |
|---|---:|
| 1–2 | 24 |
| 1–3 | 64 |
| 1–4 | 24 |
| 2–3 | 24 |
| 2–4 | 9 |
| 3–4 | 24 |
| **Total** | **169** |

The read-exchange permutation is diagonalized by explicit two-element orbit sums and differences, preserving the 11 fixed products. The three commutator records are generated separately from the three pairs of qubit basis elements; each commutator reduces to one basis element and the cross-read difference is exchange-odd. The implementation then evaluates the two exchange signs from:
1. whether the read exchange acts on the same-end record;
2. whether the read-link exchange changes the occupied-qudit set, treating the shared qutrit as one qudit.

The per-record radicand is k = (3 if X=-1 else 1) × (2 if Y=-1 else 1). The readout dimension is computed as two read-link operator spaces and one traceless unread-link space:
(3×2)² × (3×2)² × (3²−1) × (2²−1) = 31,104.

## Reconstructed result

| Exchange sector | Records | Weight |
|---|---:|---:|
| X=+1, Y=+1 | 79 | 1 |
| X=+1, Y=−1 | 48 | √2 |
| X=−1, Y=+1 | 42 | √3 |
| X=−1, Y=−1 | 3 | √6 |
| **Total** | **172** | |

Therefore the independently reconstructed value is:

\[
\alpha_{\mathrm{candidate}}
=
\frac{79+48\sqrt{2}+42\sqrt{3}+3\sqrt{6}}{31104}
\]

\[
\alpha_{\mathrm{candidate}}^{-1}
=
137.0359991895661550291837440208667995664086846738542655412494771889732\ldots
\]

The aggregate sector counts match the author's committed records.csv classifications. This is a cross-check against the published intermediate artifact, not a proof that the artifact's physical interpretation is correct.

## Controls

The local reference suite has 14 tests:
- basis dimensions, tracelessness and Frobenius orthogonality;
- exact qubit commutator expansion into a single basis element;
- 169 raw products, 169 product eigenrecords, three commutator records, 172 total;
- exact sector multiplicities and normalized radical expression;
- raw product enumeration order reversal (same orientation-free record digest);
- reverse basis order for d=2 and d=3 (same coefficients and candidate);
- removing commutator records changes the result;
- suppressing link movement changes the result;
- replacing the read-exchange permutation with the identity is rejected by the commutator eigencondition.

Run from this directory:

    python -m unittest -v test_chain_alpha_independent.py
    python -m pytest -q
    python -m compileall -q .
    python chain_alpha_independent.py --out independent-result.json

No third-party Python dependency is required.

## Formal and physical claim boundary

The author's Lean artifact is a finite kernel-checked computation over its definitions. Its README explicitly separates that computation from the premises of those definitions and the Photon Conjecture identifying the number with the physical Thomson-limit fine-structure constant. The Lean source has not been executed in this environment: neither lean nor lake is installed here. This package does not claim a Lean pass.

The independent reconstruction confirms the finite combinatorial arithmetic under the stated definitions. It does **not** establish:
- that the axiom or five definitions are uniquely compelled by physics;
- that the model is equivalent to QED or the Standard Model;
- that the selected qutrit-qubit link is a photon;
- that the candidate equals alpha(0);
- that nearby or alternate model choices are independently ruled out;
- that the numerical agreement is a prospective prediction rather than a post-selection-sensitive match.

The next acceptance gates remain: Rust reimplementation and parity check; Lean 4.35.0 execution with stdout/toolchain/source digest; complete choice-space sensitivity enumeration from Supplement S9; independent proof/validation of the read-cap bridge; and at least one novel, preregistered observable prediction not used to select the present constant.
