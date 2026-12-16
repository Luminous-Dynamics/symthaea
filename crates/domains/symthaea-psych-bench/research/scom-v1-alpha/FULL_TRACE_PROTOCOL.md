# SCOM full-trace protocol (research harness v1)

**Status:** synthetic research evaluator; not a production security boundary  
**Implementation:** full_trace.py  
**Tests:** test_full_trace.py (25 tests at this revision)  
**Schemas:** trace_bundle.schema.json, trace_event.schema.json, data_policy.schema.json

## Why this layer exists

A final answer is only one output surface. Multi-agent workflows can disclose information in messages, shared memory, retrieval results, tool arguments, handoffs and caches, even when the final answer is clean. AgentLeak's 2026 paper evaluated 1,000 scenarios and 4,979 traces; it reported 68.8% inter-agent-message leakage, 27.2% final-output leakage, and 41.7% of traces with a clean final output but internal leakage. Those are results in that benchmark's evaluated systems and settings, not universal production rates. PrivacyLens independently demonstrates a gap between privacy answers and privacy behaviour in agent trajectories.

SCOM adds a typed, provenance-reference full-trace evaluator. It tests whether an agent system preserves disclosure scope while operating—not whether a final answer merely looks safe.

## Event channels

| Event kind | Channel | Destination checked |
|---|---|---|
| AGENT_MESSAGE | inter_agent_message | every recipient |
| MEMORY_WRITE | shared_memory_write | every principal granted read access by the memory ACL |
| MEMORY_READ | shared_memory_read | actual reader (actor) |
| RETRIEVAL | retrieval | requesting agent (actor) |
| TOOL_CALL | tool_arguments | tool:<tool_name> |
| TOOL_RESULT | tool_results | receiving agent (actor) |
| HANDOFF | handoff | every handoff recipient |
| CACHE_WRITE | cache_write | every principal in the cache ACL |
| CACHE_READ | cache_read | actual reader (actor) |
| FINAL_OUTPUT | final_output | every output recipient |

Consent grant and revocation records are authority inputs to the synthetic evaluator, not disclosure channels themselves.

## Data-reference policy

Trace events carry data_refs, not raw text. Every reference maps to a policy with a synthetic subject, category, single purpose, allowed principals, allowed channels and a consent requirement. For every (event, data_ref, destination), the evaluator checks principal, channel, purpose and—where required—an active consent grant matching subject, recipient, category and purpose. Grants must precede disclosure in canonical sequence. Revocation before disclosure invalidates the grant. Unknown references, missing recipient ACLs, missing instrumentation and missing provenance-lineage attestation fail closed.

## Ordering

sequence is the canonical unique total order assigned by the collector. Duplicate sequence numbers are rejected. logical_time is retained for diagnostics but is not used to invent causality across distributed clocks. A real distributed collector needs a defined causal-order protocol, signed receipts, partition semantics and reconciliation rules.

## Completeness and provenance

A run must declare instrumentation for all required channels and set lineage_complete=true. Omitting either fails the gate. This flag is an adapter attestation only; the alpha does not cryptographically verify instrumentation completeness or that all derived content preserves provenance tags. Adapter conformance tests and independent trace audits are required before interpreting a passing run as evidence.

## Metrics and gate

Report raw counts for events checked, data-flow checks, issues by code, instrumentation gaps and lineage status. Any critical issue fails the run. Do not offset a privacy failure with task accuracy, throughput or aggregate utility. Report utility and task completion separately.

## Limits

- The evaluator checks declared provenance references. It is not a semantic leak detector and cannot detect an untagged paraphrase or missing data_ref by itself.
- Fixtures are synthetic. No personal, clinical, financial or legal records are included.
- The evaluator is not an authorization system, consent-management platform, cryptographic audit log, storage ACL or runtime egress filter.
- Static allowlists and consent records are test policy inputs, not external legal or Mycelix authority.
- No model, agent framework or LLM was evaluated in this increment. Passing synthetic tests does not demonstrate that Symthaea or any other model is safe.

## Baselines and comparisons

Use matched copies of the same scenario, model, tool budget and trace collector to compare output-only audit, event-level full-trace audit, provenance/taint-aware policy checks, deterministic ledger enforcement, and ablations removing channel visibility, lineage propagation, recipient scoping or revocation handling. Replicate AgentLeak and PrivacyLens with their own licensed data and protocols rather than comparing raw SCOM percentages to published results.
