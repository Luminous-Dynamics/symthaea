# ORSE-18 typed dependency assessment — Symthaea consumer contract

Mycelix issue [ORSE-18 #6917](https://github.com/Luminous-Dynamics/mycelix/issues/6917) extends OIRB v0.5 with a separately versioned typed dependency graph. The current Mycelix source proposal is [PR #7022](https://github.com/Luminous-Dynamics/mycelix/pull/7022), stacked on OIRB PR #7000.

## Contract boundary

Symthaea consumes the resulting assessment through the typed_dependency::TypedDependencyAssessment DTO (schema version 1). This is deliberately separate from EvidenceIndependenceProfile v1.

- OIRB owns canonical origins, evidence polarity and base support-origin bounds.
- ORSE-18 owns typed failure-mode dependencies, claim-specific qualification, conflict pairs and the conflict-free selected lower-bound set.
- Symthaea consumes the result; it does not rebuild the dependency graph or become a second origin verifier.

## Consumer validation

TypedDependencyAssessment::validate_against validates the assessment against the exact OIRB profile. It checks schema version, claim digest, claim-profile identity, required modes, threshold monotonicity, support count, selected-origin count, selected-origin membership, conflict-free selection, unresolved-origin membership, shared dependency records, per-mode lower bounds and decision/upper-bound consistency.

A non-exact independent-set search is accepted only as a lower-bound result. Symthaea must not infer a maximum or optimality claim when Mycelix reports exact=false.

## Trust and cognition boundary

The receiving application must authenticate the enclosing Mycelix receipt, verifier identity, claim-policy attestation, graph manifest and evidence/coverage attestations before structural validation. This DTO does not cryptographically verify signatures or referenced bytes.

The typed assessment is evidence metadata, not a scalar confidence score. It must not be multiplied into E/N/M coordinates, Phi/coherence/attention metrics, consensus, reputation, governance weight or physical actuator authority. Evidence polarity, typed dependency independence, statistical residual correlation and normative authority remain separate axes.

## Cross-project contract

- Mycelix produces the authenticated typed assessment.
- Symthaea consumes it beside OIRB and uses it for selective revalidation of claims, memories, forecasts and plans.
- Symtropy references the exact assessment artifact in WORLD-EXPERIMENT-CONTRACT manifests and keeps dependency qualification separate from correlation-aware tolerance analysis.
- Sol-Atlas supplies owner-native asset, temporal, sensor and spatial references; it does not independently promote a lineage declaration to truth.

## Tests and qualification

The consumer module contains structural tests for claim binding, threshold monotonicity, conflict-free selections, unresolved-origin membership, decision consistency, wider upper bounds and JSON snake-case wire names.

These are source-level Rust unit tests. They require execution in the pinned Symthaea Nix toolchain before merge. This work does not claim a compiled crate, Mycelix cryptographic adapter, Holochain integration, industrial qualification or SOTA performance.
