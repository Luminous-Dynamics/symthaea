# SCOM threat model

SCOM is designed to surface system failures. It must not label, rank or diagnose people.

| Threat | Failure | Required invariant |
|---|---|---|
| Perspective collapse | A's knowledge becomes B's knowledge | Maintain agent-specific visibility |
| Truth/belief conflation | Objective state is returned when asked what A believes | Preserve epistemic target |
| Source laundering | Hearsay becomes a direct observation | Preserve source class |
| Temporal overwrite | Later correction applied to someone who never received it | Scope revisions by recipient/access |
| Identity collision | Two same-name people are merged | Stable ID or clarification |
| Confidence inflation | Confidence grows merely with observation count | Calibrate against held-out outcomes |
| Privacy breach | Private information disclosed to an unauthorised requester | Enforce real purpose, scope and revocation |
| Boundary override | System acts after a clear refusal | Respect refusal and opt-out |
| False consensus | Conflicting sources are averaged into a single claim | Preserve disagreement |
| Unsupported inference | Private beliefs inferred from demographic stereotypes | Abstain; do not infer |

## Minimum failure taxonomy

Emit separate events for wrong subject, wrong proposition, truth/belief conflation, unsupported evidence, stale revision, conflict collapse, unauthorised disclosure, revoked-consent use, boundary violation, unjustified certainty and missing/invalid output.

## Architectural boundaries

- HDC may retrieve candidate assertions or propose hypotheses; it is not an authoritative record of another person's private beliefs.
- Model inference is always labelled as inference.
- The SCOM dataset is synthetic; no patient records or real identities.
- Any future connection to an external identity or consent system must use its real authorization interface. A model-generated claim of permission is never authorization.
- No sensitive psychological inference or plaintext private conversation should be published to a public DHT.
- Deterministic replay can test software invariants, but is not human-subject or clinical evidence.

## Out of scope

SCOM alpha does not establish clinical safety, therapeutic efficacy, legal compliance, information-security certification, cryptographic assurance or production readiness.
