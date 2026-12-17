# WSP permutation-orbit qualification (S4 / CfC)

**Scope:** test-only metamorphic qualification on a one-layer, non-residual, non-backbone, unidirectional CfC network with hidden width 4. This is an incremental acceptance test for SWI permutation issue #11392 and the existing HLB/WSP branch (#10751), not a new editor, alignment service, or parameter mutation path.

## Why this test is needed

The existing HLB/WSP branch already implements activation signatures, hidden-unit assignment, canonicalization, a Gaussian permutation-information-gain probe selector, and single-/multi-layer permutation-preservation tests. The additional qualification is whether a **nontrivial WSP edit** commutes with the hidden-unit permutation action, while raw-coordinate reuse and random matched-sparsity controls do not.

## Metamorphic property

Let P be a hidden-unit permutation and T_P transport parameter coordinates through input rows, recurrent rows/columns, hidden bias, tau and output columns. For a source-bound WSP program E, let E_P be the same semantic edit with its coordinate transported through P. The acceptance property is:

`f(E(theta), x) ~= f(E_P(T_P(theta)), x)`

The canonicalization path checks that the existing functional-signature alignment recovers the correspondence, canonicalizes each non-identity candidate, and then applies the exact original source-bound program. The identity element is already canonical and is edited directly; the existing canonicalizer intentionally rejects a no-op canonicalization. Each edit receipt is deterministically bound to the source and candidate model digests, architecture/manifest digests, ordered functional-probe digest, and permutation map. Raw and random controls reuse the same candidate-bound receipt, isolating only the coordinate choice.

## Arms

1. No edit baseline.
2. Source-coordinate edit: one-coordinate `AddDelta` to source unit 0's learned time constant.
3. Permutation-transported edit: same semantic role and absolute delta, applied at the corresponding candidate coordinate.
4. Canonicalize then edit: use the existing alignment/canonicalization receipt, then the original program.
5. Raw-coordinate reuse: apply offset 0 without transport; correct only when the permutation fixes unit 0.
6. Seeded random matched-sparsity control: one tau coordinate and the same absolute delta, chosen by a deterministic hash-derived random stream.

## Group-action integrity

A second test checks the transformation itself, independently of the WSP edit: all 24 permutations followed by their inverses must recover the exact source parameter fingerprint, and all 24×24 ordered permutation pairs must compose to the same fingerprint as their explicitly composed permutation. This validates identity/inverse/composition behavior for the implemented S4 action across the complete typed CfC parameter groups.

## Frozen fixture and criteria

- Genesis-seeded CfC; input/output width 2; hidden width 4; one layer; no backbone, residual or bidirectionality; online learning disabled.
- Exhaust all 24 elements of S4.
- Six fixed input/elapsed-time probes and identical reset/forward semantics across arms.
- Exact architecture and manifest identity; each candidate program binds its own model digest and the same frozen target-specification digest. Probe/evidence receipt IDs bind the source/candidate pair, probe corpus and permutation map; controls reuse the candidate receipt.
- Pre-edit function-equivalence is explicitly checked for every permuted model against the source baseline before any WSP edit is materialized.
- Group action: 24/24 inverse recoveries and 576/576 composition checks must match exact parameter fingerprints.
- Pre-edit permutation output error < 5e-6 for all 24 transformations.
- Transported edit output error < 5e-6 for all 24 transformations. Canonicalize-then-edit output error < 5e-6 for all 23 non-identity transformations; the identity element is already canonical and is tested by direct edit.
- Raw-coordinate arm runs on all 18 transformations that move source coordinate 0; at least 12 must be non-equivalent.
- Random matched-sparsity arm runs on all 24 transformations; at least 12 must be non-equivalent.
- All candidates are materialized on clones; no live model is mutated.

## Claim ceiling and next work

This is an exact small-orbit metamorphic test, not a performance or SOTA benchmark. It does not establish equivariance for residual, backbone, bidirectional, multi-layer or HDC-LTC topologies. The branch already has a separate two-layer canonicalization test. It does not establish causal repair, task-accuracy improvement, cross-checkpoint transfer, or deployment safety. Follow-up under #11392 should extend width 5/6 sampled orbits, tied/near-tied units, multi-group edits, multi-layer transport and independently authored held-out function probes.


Machine-readable contract: `docs/research/wsp-s4-permutation-orbit-v1.json`. Its status is `protocol_contract_only`; the JSON is a protocol contract, not an execution receipt. Actual exact-head execution state belongs to the GitHub workflow and its source-bound receipt.

The machine-readable JSON contract now records the 24 inverse-recovery and 576 composition checks separately from the function/edit orbit checks.
