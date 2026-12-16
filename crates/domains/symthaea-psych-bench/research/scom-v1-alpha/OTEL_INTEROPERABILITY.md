# SCOM OpenTelemetry interoperability note

**Status:** privacy-minimizing local projection prototype; not an OTLP exporter.

The dedicated OpenTelemetry GenAI semantic-conventions repository defines operation names including `gen_ai.execute_tool`, `gen_ai.retrieval`, `gen_ai.search_memory` and `gen_ai.upsert_memory`. The tool execution span is intended to cover the logical operation including retries through response, failure or cancellation. See https://github.com/open-telemetry/semantic-conventions-genai.

SCOM's `otel_projection.py` uses these operation names only where the event semantics match. SCOM-specific event types retain a `scom.*` namespace. Actor IDs, recipient IDs, data references, policy IDs, purpose and tool names are salted hashes; raw payloads, prompts, secrets and HDC vectors are never exported by the projector.

This is a projection demonstration, not SDK instrumentation, OTLP export, W3C trace-context propagation or proof of completeness. A production adapter should use standard span kinds/attributes where appropriate, add W3C trace and span context, record retry and cancellation outcomes, and independently test that sensitive content is absent from attributes, events, exception messages and logs.

OpenTelemetry improves interoperability and observability. It does not itself authorize disclosure, prove provenance, or establish a complete trace. The adapter must fail closed when required instrumentation or lineage is absent.
