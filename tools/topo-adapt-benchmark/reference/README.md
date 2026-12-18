# TOPO-ADAPT bounded reference tools

## Multi-step decentralized fixture verifier

The Python reference tool is standard-library-only. It contains a fixed-policy universal-trace verifier and a bounded exhaustive local-policy synthesizer for the v0.1 two-stage fixture manifest. It is not a controller, runtime, Rust implementation, or industrial assurance component.

From the repository root:

```sh
python3 tools/topo-adapt-benchmark/reference/verify_multistep_fixture.py \
  tools/topo-adapt-benchmark/fixtures/decentralized_multistep_known_answers_v0_1.json
```

The v0.1 verifier checks the seven authored protocol cases across two fixtures against all listed initial worlds and delivery traces. Where a synthesis expectation is present, it enumerates deterministic local-history policy tables under the declared candidate cap; every candidate is independently passed through the fixed-policy verifier. A complete negative result means no policy exists in that enumerated class. A dedicated cap-exhaustion control demonstrates that a viable frozen policy may exist even though synthesis returns `UNKNOWN_CAP_EXHAUSTED`; this must not be interpreted as no policy. It enforces local-history-indexed policies, forbidden hidden-state inputs, complete delivery traces, timely delivery, sender/receiver semantics, message debit on send, action debit, terminal admissibility and protected reserve. The second fixture shows an early transition debit consuming the reserve needed by the otherwise viable timely-message policy. It rejects explicitly forbidden policy-table fields such as hidden-world-indexed actions.

Current synthesis scope is intentionally narrow:
- two agents;
- two decision stages;
- one directed message opportunity at the second stage;
- a finite list of message-delivery traces;
- deterministic local policy tables;
- finite terminal successors;
- at most one declared directed message template per protocol, selected by sender A at stage 1;
- deterministic local-history policy tables and a finite synthesis candidate cap;
- a cap-exhaustion negative control that preserves UNKNOWN rather than turning partial search into a negative result.

This does not yet implement arbitrary horizons, multi-round request/reply, acknowledgement knowledge, queue state, duplicate/reorder execution, more than two agents, or generic policy synthesis. Those remain in #14584.

The companion `test_multistep_fixture.py` includes 11 unit tests for known answers, late/lost messages, hidden-state leakage, reserve rejection, mutation controls, permutation invariance and cap-exhaustion UNKNOWN behavior. Tests use the repository manifest by default. The `TOPO_ADAPT_FIXTURE` environment variable can point the suite at a separate schema-compatible fixture during local development.

The Python implementation is intended to provide a distinct-language reference for future Rust integration. Agreement with its fixtures is not proof of the Rust implementation, real-world delivery, model completeness, or industrial safety.
