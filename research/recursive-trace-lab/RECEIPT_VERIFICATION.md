# Independent verification of stochastic TV receipts

**Status:** research prototypes (2026-12-18). Scripts: `verify_exact_tv_receipts.py` and `verify_weissman_tv_receipt.py`.

These verifiers are a second layer beneath typed certificate composition. They address deterministic finite-kernel approximation and statistical estimation separately.

## Exact finite-kernel receipt

For known finite distributions, the script recomputes
`TV(p,q) = 1/2 * sum_y |p(y)-q(y)|`
using exact `Fraction` arithmetic. It checks nonnegative, exactly normalized rows; explicit `NEVER`; complete source-manifest coverage; canonical true/approximate joint-law digests recomputed from every source row and exact rational outcome mass; operator-pair digest; receipt SHA-256; and the maximum over all source rows. A claimed uniform radius is accepted only when every listed source row is covered and the recomputed maximum is no larger than the claim.

Local fixture: three source rows, observed maximum exactly `1/20`, declared radius `1/20`. Twelve negative controls reject stale/mismatched receipts, incomplete/duplicated/malformed rows, invalid probability laws, missing NEVER, unsupported version and understated radius.

Run the self-test with `python3 scripts/verify_exact_tv_receipts.py`. For a receipt file, provide `--receipt` plus expected SHA-256, pair digest, source-scope digest, source/destination law digests and maximum radius. Expected values must come from a trusted registry; using values read from the same untrusted receipt defeats the binding.

## Finite-sample statistical receipt

For alphabet size k, n conditionally i.i.d. draws from one source row, simultaneous family size M and family-wise alpha, the Weissman L1 inequality plus TV=L1/2 and Bonferroni gives

`rho = min(1, sqrt(log((2^k - 2) * M / alpha) / (2*n)))`.

The script checks the family ID, selected operator pair, candidate-set digest, source manifest, complete outcome alphabet (including NEVER), per-row integer counts, and that the declared bound covers the worst row radius. The family size must cover at least every source row of the selected operator, and should count every row/operator candidate included in adaptive selection.

The receipt explicitly declares `conditionally_iid_transition_draws_given_source_state`. If the rollout/sampling process is dependent or adaptively selected in a way that violates this assumption, this bound must not be used; derive a valid martingale/dependent-data bound instead. The metadata flag does not prove the assumption itself.

Fixture: 3 source rows, 3 outcomes, 400 samples per row, family size 9 and alpha .05 gives required radius approximately .093439; declared .094 passes. Ten negative controls reject stale or mismatched metadata, unsupported sampling design, incomplete support, family-size undercoverage and underreported confidence radius.

Run `python3 scripts/verify_weissman_tv_receipt.py` for the self-test.

## Assurance boundary

These checkers do not authenticate evidence digests; expected digests must be anchored in signed provenance or a trusted registry. The exact checker verifies the supplied finite laws, not their fidelity to the environment. The statistical checker verifies a radius conditional on its declared sampling assumptions, complete candidate family and support; it cannot prove those assumptions from counts alone. A hashed state list does not prove it contains every deployment-reachable state. Uniform coverage over all reachable rows is a strong requirement, and finite support may be insufficient for learned or partially observed systems.

Do not conflate estimated uncertainty with deterministic abstraction error. KL, Wasserstein, reward error, average held-out error and numerical backward error are not TV certificates without a separate valid conversion on the same output law and source scope.

## Local results

| Verifier | Positive fixture | Negative controls |
|---|---|---:|
| Exact finite-kernel TV | maximum row TV = 1/20 | 12 |
| Weissman finite-sample TV | radius ≈ 0.093439 ≤ 0.094 | 10 |

These are deterministic self-tests, not a security audit or real-agent coverage guarantee. Next: generate receipts from actual kernel/controller artifacts, anchor them with signed provenance, and run at least 100,000 generated-valid/invalid differential mutations. A local 10,000-call deterministic screen (2,500 valid and 2,500 invalid cases per verifier) recorded zero false accepts and zero false rejects; the 100,000-call hardening target remains open. Use sharper martingale or empirical concentration bounds only after matching their assumptions to the rollout process.

## Reachability-derived source scope

The companion `REACHABLE_SOURCE_MANIFEST.md` verifier derives the reachable finite-state support from all initial states and the positive-probability edges of a content-addressed Markov kernel. It emits the same source-scope digest used by exact and statistical TV receipts. This improves on hashing a caller-supplied list, but still depends on the kernel artifact and initial-state set being the actual deployed model and complete; digest roots require trusted provenance.

## End-to-end orchestration

`ASSURANCE_BUNDLE.md` and `scripts/verify_assurance_bundle.py` compose the finite-kernel reachability derivation, exact rational TV receipt and Weissman confidence receipt. The orchestrator enforces one shared derived source-scope digest and one operator-pair digest across the bundle. Its outer bundle SHA-256 binds all expected metadata and receipts, but must be externally trusted.

## Derived operator-pair contract

The bundle verifier no longer trusts a free-standing operator-pair label. It derives the pair contract from the kernel/model digest, exact-TV law endpoints, controller identity/digest/semantics, state schema, target set, source scope, clock identity/unit/origin and explicit joint destination/raw-time/NEVER law semantics. Exact and statistical receipts must both carry the resulting digest. The exact-TV block is mandatory as the pair's true/approximate law endpoint source.
