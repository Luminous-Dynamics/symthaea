# RFC: Social Epistemic Ledger alongside HDC

**Status:** research proposal; no production source changes in this contribution.

## Problem

A compact vector representation can support similarity, retrieval and candidate generation, but does not by itself record which agent observed or asserted a proposition, when they could access it, to whom the information may be disclosed, or whether the assertion is disputed, superseded or retracted.

The current public `src/brain/social_coherence.rs` prototype models belief/desire/intention with HDC and increments model confidence per observation. The benchmark hypothesis is that confidence should be measured against predictive calibration, not treated as a side-effect of observation count.

## Proposed shift

Do not model a person as a single inferred mental-state vector. Maintain an append-only ledger of scoped assertions, and derive a separate epistemic view for each agent. HDC remains useful for retrieval and hypothesis generation; it is not the authoritative record.

Illustrative assertion tuple:

`(assertion_id, agent_id, proposition_id, stance, source_class, source_ref, event_time, access_time, audience_scope, status, revision_of, calibrated_probability)`.

Source classes include direct observation, first-person statement, received message, hearsay, public record, model inference and unknown. Status includes active, disputed, superseded and retracted.

## Invariants

1. **Visibility isolation:** an event observed by agent A does not update B unless B observes it or receives an accessible communication.
2. **Belief ≠ truth:** preserve the target of the query (world state, A's belief, or A's belief about B).
3. **Source provenance:** hearsay is not direct observation; inference is never relabelled as testimony.
4. **Scoped revision:** corrections update only those views that received or could access them; prior events remain auditable.
5. **Conflict preservation:** contradictory active sources remain disputed unless adjudicated with explicit evidence.
6. **Calibrated confidence:** separate proposition confidence, source reliability and relational trust. Correlated observations do not count as independent evidence.
7. **Authority separation:** the model cannot create consent or grant access. Any real disclosure requires a separate identity/consent/authorization check.
8. **Inference restraint:** weak proxies and stereotypes do not justify private psychological claims. Unknown and clarify are valid outcomes.

## Migration proposal

- Keep current HDC behavior unchanged.
- Instrument only synthetic trace export.
- Build a deterministic event-ledger prototype behind an experimental feature.
- Compare vector-only, ledger-only and hybrid variants using SCOM and existing social/ToM benchmarks.
- Add property-based visibility/identity tests, time/revision tests, calibration tests and race tests for authorization changes.
- Promote only after clean-checkout Rust formatting, compile/tests, independent review and reproducible evidence.

## Success criteria

Improved agent-relative belief/identity accuracy; no increase in critical privacy or boundary failures; demonstrably better calibration; robustness to aliases, correlated evidence and delayed corrections; acceptable latency and memory costs; replication by an independent team.

This RFC does not claim human-like ToM, consciousness, empathy, clinical efficacy or legal compliance.
