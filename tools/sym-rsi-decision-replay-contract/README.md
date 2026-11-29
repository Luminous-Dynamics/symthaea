# Standalone scientific decision/replay contract harness

This crate compiles the production support modules directly:

- scientific_decision_replay.rs: prospective decision, action payload, causal-design, evaluator-resolution and cost contracts.
- evolutionary_rescue_custody.rs: custodian-only replay archive, evaluator capsule, digest linkage and decision-prefix construction.

The harness is intentionally outside the root Cargo workspace. The root workspace currently fails during member enumeration because crates/core/* includes crates/core/symthaea, which has no checked-in Cargo.toml. Cargo fails before package selection or compilation. Do not fabricate a package manifest to mask that workspace defect.

The small common::SerializedWorld and symthaea_futures_symtropy::evolutionary_rescue shims reproduce the serde field shape used by the custody projection. They allow schema, digest, leakage and temporal-prefix tests to execute without pulling the full simulator/domain graph into this isolated target.

Qualification boundary: this harness tests the actual production support-module source and its unit tests, but its shim does not prove integration against the real symthaea-futures-symtropy crate, the real SerializedWorld helper, the example CLI or the full workspace. Those still require a successful package-level build after the workspace closure is repaired.

Run:

    cargo test --locked --manifest-path tools/sym-rsi-decision-replay-contract/Cargo.toml
    cargo clippy --locked --manifest-path tools/sym-rsi-decision-replay-contract/Cargo.toml --all-targets -- -D warnings


## AS-Bench outcome join extension

`src/asb_campaign_outcome.rs` adds a narrow composition contract for #14304. It binds:
- the exact ordered experiment-batch digest from `asb_action_payload.rs`;
- the existing candidate `DecisionProposal` and evaluator-owned `EvaluatorResolution`;
- the exact adapter-owned Lab API job-receipt reference and receipt digest;
- the validated stage-result manifest digest;
- all ordered stage receipts in a campaign; and
- separate discovery and held-out-learning gate receipts.

It does **not** reimplement #10921/#10947's Lab API, catalog, job lifecycle, result-row or metric logic. It consumes the adapter's canonical receipt/evidence references. A campaign is a joint pass only when both gate verdicts are independently `passed`; `failed` and `not_evaluated` cannot be offset by the other gate. Numeric task metrics and thresholds remain upstream-owned.

The replay and digital-twin backends are represented distinctly. No `live` backend is admitted by this v1 contract. The link checks SHA-256 consistency and exact reference equality, not cryptographic identity or execution isolation. They do not establish independent replay; that still requires #13818's separately controlled verifier service, authenticated receipts and OS/service isolation.

Qualification is limited to this standalone harness and its deterministic tests. It does not establish a live AS-Bench request, completed campaign, official benchmark submission, scientific discovery, or Symthaea performance.

The gate-receipt join also pins the same campaign result-manifest digest in both the discovery and learning evaluator records. A gate result computed from a different campaign manifest is rejected, preventing a superficially valid discovery receipt from being paired with a learning receipt from another run or split.


### Complete attempt denominator and cost provenance

The campaign envelope now includes an ordered projection of the adapter-owned attempt ledger and an explicit campaign lifecycle state: NotStarted, InProgress, AwaitingAdjudication, Completed, Failed, TimedOut, Aborted or Stopped. It retains:
- candidate attempts that were never submitted;
- local preflight rejections and Lab API rejections;
- queued and running jobs;
- completed jobs;
- failures, timeouts and aborted jobs; and
- an explicit cost-accounting receipt for every attempt, including `Partial` and `Unknown` completeness.

Attempt ordinals are contiguous within each stage. Each successful stage receipt must point to exactly one matching `Completed` attempt with the same request, Lab API receipt and result-manifest digests. A campaign cannot use the successful stage summary to silently omit a failed retry.

The adapter owns the canonical AttemptLedgerV1 serialization and SHA-256. This join layer treats that digest as opaque: it does not re-hash its smaller receipt-reference projection. The adapter receipt binds the exact campaign ID, compatibility-manifest digest and full attempt-ledger digest. The campaign validator checks that its parsed receipt fields match those values and joins the receipt into evaluator evidence. The independent verifier must still retrieve the receipt bytes, recompute the receipt digest, authenticate the adapter identity and reconcile the ledger against the authoritative Lab API ledger. **This does not prove that the ledger is complete or authentic:** an independent process must reconcile the adapter receipt with the authoritative Lab API campaign ledger. The digest alone cannot reveal an omitted record or authenticate its producer. That remains an explicit adapter/verifier qualification gate.

Unknown cost is retained as `Unknown`, never coerced to zero. The evaluator must retain all attempts in the cost denominator and separately report costs per submitted attempt, completed stage and jointly passing campaign.


Campaign lifecycle semantics are non-compensatory:
- NotStarted is an explicit denominator entry with no attempt records, no stage receipts, unevaluated gates and a reason.
- InProgress preserves a completed-stage prefix plus any pending/failing next-stage attempts and has no terminal reason; it is rejected when the attempt ledger shows every declared stage has a completed batch.
- AwaitingAdjudication requires every stage to have exactly one validated completed batch; the two native gate evaluations may be pending independently, so one gate may be resolved while the other remains not evaluated.
- Completed requires every stage and both gate evaluations; a joint pass additionally requires both native gates to pass.
- Failed, TimedOut, Aborted and Stopped retain the attempts made, any completed-stage prefix, and an explicit terminal reason. They can never become joint passes merely because one or both gate receipts say Passed.

The higher-level projection is not the canonical ledger. The verifier must fetch and authenticate the adapter receipt, recompute its digest over the adapter's complete record bytes, and reconcile every attempt—including cost receipts and last-observed job state—against the authoritative Lab API ledger.


### Idempotent Lab submissions and stage identity

Each attempt projection carries the exact Lab job ID separately from its request-response receipt. This is necessary because two distinct request attempts can legitimately receive the same job identity when the Lab API treats resubmission idempotently. The two request attempts remain separate denominator/cost entries, but they represent one experiment execution.

A stage summary binds one attempt, one exact Lab job ID, one ordered request payload and one validated result manifest. Other idempotent attempts may point to the same job ID with distinct response receipts and distinct cost receipts, but must agree on the exact request payload and result manifest. They do not create a second completed experiment. Two distinct completed job IDs for one stage are rejected, as is job ID reuse across stages.
