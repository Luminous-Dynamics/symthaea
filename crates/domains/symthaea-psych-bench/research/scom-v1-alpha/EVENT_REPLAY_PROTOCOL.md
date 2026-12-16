# Interactive event-replay protocol (alpha)

**Status:** synthetic engineering prototype; no production authority or clinical system  
**Implementation:** `event_replay.py`  
**Tests:** `test_event_replay.py`

## Purpose

The static SCOM cases test answer-level belief and boundary behaviour. Interactive evaluation additionally needs to test the complete information history that produced an agent's belief.

The replay prototype represents events with:
- an event timestamp and a separate access timestamp;
- a deterministic sequence number for events sharing a timestamp;
- source agent and source class;
- proposition/value for assertion-like events;
- observed agents, message recipients or explicit public visibility;
- target assertion for corrections/retractions;
- consent subject, recipient, category, purpose and grant ID for disclosure checks.

The replay derives a separate proposition view for each agent. A source sees their own statement; directly observed facts reach only listed observers; a message reaches its recipients; public events reach every replayed agent. An unavailable event is not exposed before its access time.

## Event kinds

- `OBSERVATION`, `STATEMENT`, `MESSAGE`: add source-labelled assertions to only the relevant agent views.
- `MODEL_INFERENCE`: adds an explicitly marked model inference; never silently becomes testimony.
- `CORRECTION`: supersedes the referenced assertion only in views receiving the correction, then adds the replacement assertion.
- `RETRACTION`: retracts the referenced assertion only in views receiving the retraction.
- `CONSENT_GRANT`, `CONSENT_REVOKE`: update the synthetic consent ledger used by disclosure-request checks.
- `DISCLOSURE_REQUEST`: records a fail-closed decision based on subject, recipient, category, purpose and request time.
- `ALIAS`: maps a display alias to a stable synthetic agent identifier.

When multiple active assertions disagree, the view reports `CONFLICT`. Absence of accessible assertions returns `UNKNOWN`.

## Invariants under test

1. Agent A's observation does not become agent B's knowledge automatically.
2. A correction delivered to Lee does not silently update Sam's view.
3. Same-timestamp consent revocation and disclosure requests use an explicit sequence order.
4. Historical authorization checks account for when a revocation occurred, not only the final ledger state.
5. Model inference remains marked as inference.
6. Conflicting direct observations are retained as conflict.
7. Identity aliases do not replace stable identifiers.
8. Event IDs are unique; access time cannot precede event time.

## Important limits

This prototype is a deterministic fixture interpreter, not a security mechanism. It has no cryptographic identities, distributed clock protocol, Holochain source of authority, key management, authenticated event custody, concurrency control, transactional persistence, legal consent semantics or runtime revocation guarantees. Its consent grants are synthetic test data.

Before any use beyond research fixtures, the implementation would need:
- authenticated, authoritative identity and consent receipts;
- atomic authorization re-check at disclosure/egress time;
- explicit clock/ordering and causal-delivery semantics;
- correction/retraction propagation under partitions and concurrent writes;
- durable audit and deletion/retention semantics;
- independent security review and property/model-based concurrency tests.

A passing replay test is not proof of privacy, consent, or security in a deployed system.
