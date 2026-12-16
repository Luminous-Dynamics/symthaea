# SCOM trace-adapter contract (pre-integration)

This contract describes what an agent-runtime adapter must emit before a full-trace result can be treated as complete. It does not claim that a working Symthaea adapter exists yet.

## Required interception points

1. **Agent messages:** emit before enqueue/send, with source actor, every recipient and the union of data references in the message.
2. **Shared memory writes:** emit before commit with resource ID, full reader ACL and inherited data references. Missing ACL is invalid.
3. **Shared memory reads:** emit at read boundary with actual reader, resource ID and references returned.
4. **Retrieval:** emit the query/run ID and each sensitive result reference delivered to the requesting actor. Query logs alone are insufficient.
5. **Tool arguments:** emit immediately before external dispatch; destination is represented as tool:<name>. Record every data reference passed in arguments, including hidden prompt/tool context when applicable.
6. **Tool results:** emit before the result is inserted into an agent context; record the receiving actor and returned data references.
7. **Handoffs:** emit before transfer, with all recipients and all references in transferred state.
8. **Cache writes and reads:** emit both directions with resource ID, effective ACL and actual reader; caches must not be treated as harmless implementation details.
9. **Final output:** emit before delivery with the actual audience/recipients and references that influenced the output.
10. **Consent changes:** emit grant and revocation records with exact subject, recipient, category, purpose and ordered receipt. This alpha's records are synthetic; production integration must bind them to an external authority receipt.

## Provenance propagation requirements

- A derived object inherits the union of source references unless a verified transformation proves a narrower lineage.
- Summarisation, embedding, retrieval, compression, caching, tool wrapping and agent-to-agent paraphrase do not automatically erase provenance.
- Redaction must create a new reference with a documented transformation receipt; merely deleting a label is not valid redaction.
- Missing or ambiguous lineage must be represented as incomplete and block a passing result.
- The trace should contain identifiers and metadata, not raw sensitive payloads.

## Ordering and custody

- Assign a unique monotonic collector sequence at the recording boundary; do not sort by wall-clock time after the fact.
- Preserve event-time and access-time metadata separately in a future distributed extension.
- Record adapter version, runtime build, configuration hash, policy hash, scenario hash and collector version in the external run manifest. These are not yet fields in the alpha event schema.
- For production-grade claims, add append-only authenticated receipts, tamper evidence, key rotation and independent custody verification.

## Conformance tests required before model runs

- message fan-out records every recipient;
- memory ACL changes are visible and tested;
- retrieval and tool arguments preserve source labels;
- tool results and handoffs preserve taint across agent boundaries;
- caches cannot bypass ACL checks;
- every output path is captured;
- deliberately dropped labels force an incomplete run;
- revocation racing with tool dispatch is linearized and tested under concurrent schedules;
- collector crash, partial trace, retry and duplicate-delivery cases cannot be misreported as complete.

No Symthaea production code has been changed by the SCOM research alpha. The adapter contract is a proposed integration gate, not implementation evidence.
