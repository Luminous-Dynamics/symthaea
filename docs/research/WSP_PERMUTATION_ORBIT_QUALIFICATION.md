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


## Industry positioning and the next benchmark ladder

This S4 test qualifies a symmetry contract; it is not an editor-performance leaderboard. Related work targets different problems and should be compared in separate, protocol-matched tracks:

- **WeightCode (arXiv:2611.25476, 2026-11-19):** reusable programs install capabilities into ViT-Lites and reinstantiate on independently trained compatible networks. Its reported transfer results motivate a CfC target-family transfer benchmark, but its vision tasks and Symthaea's temporal CfC tasks do not share an accuracy scale.
- **WeightLoop (arXiv:2611.07319, 2026-11-05):** a fixed reusable editor incorporates sequential experimental feedback. Compare it against per-batch re-prompting, fixed-program/no-feedback, shuffled/delayed feedback, and random matched edits under identical endpoint, observation, forward-pass and candidate budgets.
- **WSP-Scope (arXiv:2611.09382, 2026-11-06):** reports heterogeneous transfer and retains original weights on six of sixteen trajectories when candidate gains cannot be qualified. Preserve no-op/abstention as a successful disposition, and report selective risk against coverage.
- **Permutation-equivariant weight-space networks (Dayan, Eitan & Maron, ICML 2026):** provide the architecture-level symmetry baseline. Where the exact topology is supported, compare its learned equivariant representation with the existing activation-alignment/canonicalization route; do not implement a second canonicalizer in this issue.

### Staged qualification

1. **Exact finite orbit:** S4 all 24 elements, as registered here. Require zero pre-edit function violations, zero transported-edit violations, and exact group-action identity/inverse/composition.
2. **Larger exact orbit:** S5 (120 elements), with the same frozen target/probe budgets and candidate-only materialization.
3. **Sampled larger orbits:** S6/S8 and wider hidden layers with preregistered permutation sampling, independent seeds and held-out probes. Compare exact small-width enumeration with any approximate assignment/probe method.
4. **Degenerate correspondence:** tied and near-tied units, repeated signatures, low assignment margins, probe-distribution shift and misleading but shape-compatible candidates. The correct result can be abstention, not forced alignment.
5. **Topology strata:** two-/three-layer feed-forward CfC; then separately derive and qualify residual, backbone, bidirectional and HDC-LTC symmetry actions before admitting those topologies.
6. **Repair transfer:** after symmetry qualification, add paired planted-fault and healthy-equivalent cohorts. Transfer one semantic program across independently initialized compatible models and permuted parameterizations; evaluate held-out function/task utility and protected capabilities.

### Baseline tournament and metrics

For matched topology/task/evidence, compare no-edit, raw-coordinate reuse, current alignment/canonicalize-then-edit, random matched-sparsity edits, analytic repair, gradient/Adam or LoRA where meaningful, black-box search under a matched candidate budget, Deep-Align when applicable, and a permutation-equivariant weight-space editor where an implementation supports the exact architecture.

Report a vector, not one compensatory score: pre-edit function discrepancy, edit-equivariance error, canonicalization invariance/idempotence, alignment accuracy/margin, abstention precision/recall, candidate repair success, healthy-equivalent false-edit rate, protected-task regression, edit sparsity/norm, program length, probes/forward passes, candidate evaluations, editor calls/tokens, wall-clock, memory and energy. Preserve every no-op, rejected edit and rollback.

The S4 threshold is a finite correctness gate only. Future generalization claims require independently initialized model seeds, held-out functions and permutations, preregistered paired inference, and the sequential/family guardrails in #11278/#11474. No WSP-SOTA or field-performance claim follows from passing this test.
