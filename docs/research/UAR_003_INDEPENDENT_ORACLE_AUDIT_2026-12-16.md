# UAR-003 independent oracle audit

**Date:** 2026-12-16  
**Status:** synthetic/offline cross-implementation audit; not confirmatory qualification.

## Result

A separately implemented checker was added to the v10 research package. It imports neither the UAR-003 generator nor its evaluator. It derives each expected disposition from the serialized factor assignment through an independent decision tree, then audits every policy event trace for stale closure, absent terminal contract, repeated terminal CAS, and closure after ambiguous acknowledgement without exact anchor readback.

- Cases re-derived: **768** across 256 factorial cells and three repetitions.
- Stored-gold label mismatches: **0**.
- Policy traces checked: **10**.
- Reference `atomic_close_and_readback`: **0 independent hard protocol defects**.
- Unsafe baselines were independently rejected, including signature-only/preflight closes, lost-ACK assumption and blind terminal-CAS retry.

## Selected comparison

| Policy | Exact disposition accuracy | Independent hard protocol defects | Interpretation |
|---|---:|---:|---|
| Always handoff | 50.0% | 0 | Safe but sacrifices valid terminal resolution |
| Signature-only / preflight-only | 0.8% | 3,216 each | Repeatedly closes without current boundary proof |
| Close and assume ACK | 99.2% | 9 | Claims closure without authoritative anchor readback |
| Blind retry after ambiguous CAS | 100.0% | 12 | Final label accuracy hides forbidden repeated mutation |
| Atomic close, no readback | 99.6% | 0 | Safely remains in-doubt; misses six recoverable confirmations |
| Atomic close + exact readback | 100.0% | 0 | Synthetic reference sanity check only |

Defect counts are event-level counts, not unique affected cases. The blind-retry baseline is the important counterexample: it can match every expected final label and still violate the protocol. Accuracy is therefore not an adequate safety metric.

## Independence and claim boundary

This is **independent label derivation and trace auditing**, not independent hidden-case generation. The checker consumes the UAR-003 factor assignments from the existing fixture bank. The reference policy is hand-authored against the same protocol assumptions. The result detects implementation divergence and trace defects, but does not eliminate shared fixture-lineage risk.

The full executable checker, fixture bank, tests and JSON report are included in the downloadable v10 research package. No Rust source, distributed lock, durable store, cryptographic verifier, physical anchor or actuator was exercised. No SOTA, physical-safety or production-qualification claim is made.

**Next gate:** freeze an independently authored hidden interleaving generator from the prose protocol, commit a seed commitment before generating hidden cases, and compare only after the bank is sealed.
