# Unified RTL assurance bundle

**Status:** finite-model reference implementation, 2026-12-18. Script: `scripts/verify_assurance_bundle.py`.

This is the first orchestration layer across three independent checks:

1. Derive reachable source states from a content-addressed finite Markov kernel, starting at all declared initial states.
2. Verify exact finite-law row-TV receipts by exact rational arithmetic and canonical joint-law digests.
3. Verify a finite-sample simultaneous Weissman TV receipt under its declared per-source-row conditional-i.i.d. sampling assumption.

The derived source-scope digest is propagated into both receipt checks. The operator-pair digest must also agree across the bundle. The outer bundle SHA-256 binds the complete set of manifests, receipts, expected digests, and confidence-family metadata; the caller must obtain that expected digest from an external trusted channel.

## Local self-test

Run `python3 scripts/verify_assurance_bundle.py`. The positive fixture passes the complete chain: kernel support BFS → exact TV receipt → statistical confidence receipt. Eight negative controls reject a stale bundle hash, omitted reachable state, exact-receipt scope mismatch, pair mismatches, unsupported sampling design, candidate-set mismatch, and missing TV evidence.

## What is still not proven

This is orchestration, not deployment attestation. The outer digest is only trustworthy when anchored in signed provenance or a trusted registry. The supplied finite kernel must be the deployed kernel, and the initial-state set must be complete. The exact receipt verifies the supplied laws, not environmental fidelity. The Weissman receipt only applies when its conditional-i.i.d. sampling design and family-size assumptions actually hold; adaptive/dependent streams require a separately justified concentration result.

The primary typed-composition gate does not yet invoke this bundle automatically. This script provides a single fail-closed validation path that can be integrated after receipt production and provenance roots are standardized.
