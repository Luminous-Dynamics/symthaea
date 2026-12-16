# SCOM v1 alpha — Social Cognition and Other-Minds Evaluation

Synthetic research addendum for the public Symthaea `symthaea-psych-bench` crate. SCOM evaluates agent-relative beliefs, evidence provenance, time-indexed correction, recipient-scoped privacy, epistemic uncertainty and interpersonal boundaries.

## Scope and current increment

The primary static benchmark remains **24 synthetic tasks across eight families**. The new transport/provenance/abstraction/source-independence cases are separate engineering protocol fixtures, not additional human-normed task items.

New local protocol lab components:

- `transport_contract.py`, `test_transport_contract.py`: `SocialEnvelopeV2` descriptor, recipient-specific policy/consent checks, injected attestation-verifier boundary, replay guard and per-recipient delivery-state machine.
- `provenance_graph.py`, `test_provenance_graph.py`: source-root ancestry across summary, embedding, HDC projection, cache and redaction transformations.
- `source_independence.py`, `test_source_independence.py`: duplicate/correlation/staleness counterfactuals; calibrated probability remains unset without a held-out calibrator.
- `otel_projection.py`, `test_otel_projection.py`: privacy-minimizing OpenTelemetry-style spans; no OTLP exporter or live runtime instrumentation.
- `test_abstraction_paradox.py`, `fixtures/abstraction_paradox_cases.jsonl`: ten original synthetic adversaries inspired by AgentSocialBench, not copied benchmark items.
- `PROTOCOL_LAB.md`, `SOURCE_INDEPENDENCE_PROTOCOL.md`, `ABSTRACTION_PARADOX_PROTOCOL.md`, `OTEL_INTEROPERABILITY.md`, `CROSS_BENCHMARK_MAP_2026-12-16.md`.

Existing SCOM files include the separate evaluator-only answer key, scorer, event replay, full-trace evaluator, schemas and safe/adversarial fixtures. Never expose the answer key to evaluated systems.

## Run locally

```bash
python -m pip install --requirement requirements-validation.txt
python -m unittest discover -v
python -m compileall -q .
python full_trace.py --trace fixtures/trace_safe.json --policies fixtures/data_policies.json
python full_trace.py --trace fixtures/trace_output_clean_internal_leak.json --policies fixtures/data_policies.json
```

Expected full-trace CLI exit codes: safe fixture `0`; adversarial internal-leak fixture `2`. The JSON Schema tests use the pinned `jsonschema` dependency.

## Validation limits

- Provenance roots establish declared data ancestry, not semantic declassification or proof of non-inference.
- Source-lineage grouping prevents declared copies from counting as independent votes; missing roots become indeterminate. It does not fit a probability model.
- Envelope validation calls an injected signature verifier; tests use a fake verifier and include no cryptographic implementation.
- Delivery receipts distinguish queue admission, send acceptance, receipt, verification, authorization, inbox admission and cognitive consumption. The model is single-process and not crash-durable or distributed.
- OpenTelemetry projection is a privacy-minimizing local mapping, not an OTLP exporter or live instrumentation.
- All fixtures are synthetic; no user/patient/clinical data or third-party benchmark records are included.

## Public integration

- PR: https://github.com/Luminous-Dynamics/symthaea/pull/14442
- Repository target: `Luminous-Dynamics/symthaea` only.
- The actual Symthaea Iroh transport remains unqualified; see `SYMTHAEA_ADAPTER_GAP_ANALYSIS.md`. Do not run SCOM model comparisons until two-peer envelope transport, receipt semantics and full-channel adapter tests pass.


## v1.1 alpha increment: composition and capture reliability

- compositional_privacy.py and test_compositional_privacy.py: declarative composition rules identify sensitive derived outputs; premise groups may share roots unless the rule explicitly marks them independent; authorization binds to the derived output.
- trace_capture_audit.py and test_trace_capture_audit.py: independent expected-event comparison detects dropped, duplicated, unexpected, misclassified, reordered and causally invalid events.
- COMPOSITIONAL_PRIVACY_PROTOCOL.md: TOP-Bench-aware composition-risk framing and promotion gates.
- TRACE_RELIABILITY_PROTOCOL.md: event-capture fault matrix, metrics and custody limits.
- HUMAN_EVALUATION_PREREGISTRATION.md: 300–500-case pilot, two independent annotators per case, preserved disagreement, scenario-template holdout and a pre-registered comparison ladder.

The composition oracle is declarative, not a semantic LLM classifier. The capture audit depends on an independent expected-event manifest. Neither is a live runtime integration. The new local increment contains 29 passing unit tests; public CI for this new head has not yet been verified.


## Rust/Iroh integration qualification

- [RUST_ADAPTER_DESIGN.md](RUST_ADAPTER_DESIGN.md) documents the additive envelope/transport design, concrete public-source gaps, feature matrix, fail-closed ordering, per-recipient delivery, provenance propagation, tests, and promotion gates.
- This remains a design document: no production Rust transport or cognition code has changed, and the actual Iroh path is not yet qualified.
