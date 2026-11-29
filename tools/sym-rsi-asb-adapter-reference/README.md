# Autonomous Science Bench compatibility reference

This standalone offline Rust crate validates the pinned AS-Bench v0.1 compatibility manifest and public Lab API v1 contracts.

## What it checks

- Upstream repository and exact commit pin.
- Ten Git blob identities, including the two private lab campaign-rule files whose public-card projections are checked in as fixtures.
- Exact replay and digital-twin campaign identities, task paths, round/batch arithmetic, discovery and held-out-learning thresholds, reference-result labels, licenses and measurement provenance.
- Public campaign card, campaign status, catalog, submission preflight and experiment-job response contracts.
- Strict separation of agent-visible public campaign metadata from lab-private configuration. In particular, public campaign cards must not contain the private `backend` field.
- Status consistency: completed/active stage progression, active job and budget accounting.
- Catalog design-ID presence, uniqueness, requested stage and pool size; local fail-fast checks for duplicate, ineligible, previously measured and over-budget selections.
- Job lifecycle: `queued` and `running` are pending; `failed` never advances a stage; only a completed job with a complete result batch, matching result-design identities, and every declared measurement present with its declared scalar/file type advances a stage.
- A small offline end-to-end fixture path through campaign, status, catalog, batch preflight and completed-job checks.

The canonical API implementation is `src/api_contract.rs`; job status and result-row lifecycle are shared with `src/job_lifecycle.rs`. There is one API contract owner, not parallel validators. The code is transport-independent and makes no HTTP requests.

## Pinned campaign fixtures

Two exact public-card projections are generated from the pinned upstream campaigns:

- `fixtures/asb_lab_v1/nuclease_campaign_card.json` — replay, 4 × 96 = 384 measurements.
- `fixtures/asb_lab_v1/propylene_campaign_card.json` — twin, 3 × 20 = 60 measurements.

The source task configurations are pinned by their Git blob identities in the compatibility manifest. The twin fixture's provenance remains distinct: the upstream task says its results comprise exact published measurements plus surrogate-model outputs, not live laboratory measurements.

## Run

```bash
cargo fmt --manifest-path tools/sym-rsi-asb-adapter-reference/Cargo.toml -- --check
cargo clippy --manifest-path tools/sym-rsi-asb-adapter-reference/Cargo.toml --all-targets -- -D warnings
cargo test --manifest-path tools/sym-rsi-asb-adapter-reference/Cargo.toml
cargo run --manifest-path tools/sym-rsi-asb-adapter-reference/Cargo.toml -- docs/research/adapters/SYM_RSI_ASB_COMPATIBILITY_MANIFEST_V0_2026-11-07.json
cargo run --manifest-path tools/sym-rsi-asb-adapter-reference/Cargo.toml -- --api-fixtures
```

There are 38 authored Rust tests: 24 public API contract tests, nine job-lifecycle tests and five manifest tests. The public API tests include missing-measurement, non-numeric scalar, blank file-reference and duplicate result-ID negative controls. They have not been executed in the current environment.

## Authority and claim boundaries

- The remote AS-Bench lab remains authoritative for stage order, eligibility, duplicate prevention, accepted batches, budgets, asynchronous status and the ledger.
- The upstream verifier remains authoritative for hidden truth and scoring. This crate never receives verifier truth.
- Client-side catalog and submission validation are fail-fast checks, not a replacement for server validation.
- The manifest checker validates local compatibility declarations. It does not fetch upstream content or authenticate Git history, execution, task custody or scientific truth.
- Upstream reference scores are not Symthaea results.
- Replay values are published measurements. Twin values are model-mediated; neither is a live-lab result.
- No campaign is run, no benchmark is submitted, and no scientific-discovery or R4 claim is made by these tools.
- The crate is intentionally outside the production Cargo workspace. It introduces no production network client, evaluator, receipt/signing service, scheduler, memory service or promotion authority.
- No Rust compilation, formatting, Clippy, unit-test or CI pass is claimed until those commands execute on a Rust toolchain.


## Append-only attempt and cost ledger

The standalone adapter contract now includes `src/attempt_ledger.rs`. It composes with the existing `job_lifecycle.rs` `JobStatus` semantics rather than implementing a second job state machine.

Each logical attempt retains:
- not-submitted and preflight-rejected candidate actions;
- Lab API rejected requests;
- accepted jobs observed as queued/running/completed/failed;
- client-side timeout and abort outcomes, retaining last observed job state when available;
- exact request payload digest, Lab response receipt, job identity and validated completed-result manifest; and
- a per-attempt cost receipt with explicit Complete / Partial / Unknown dimensions.

Unknown cost is not zero: each cost dimension is an `Option<u64>`, so `Some(0)` means measured zero and `None` means unavailable. The seven cost dimensions are inference tokens, CPU time, accelerator time, wall time, experiment units, data cost in micro-USD and human review time. The ledger rejects false Complete/Partial/Unknown labels.

The ledger also records campaign lifecycle state: NotStarted, InProgress, AwaitingAdjudication, Completed, Failed, TimedOut, Aborted or Stopped. A NotStarted ledger may be empty with an explicit reason; in-progress and terminal outcomes preserve all attempts actually made. InProgress cannot claim all declared stages are complete. AwaitingAdjudication and Completed require exactly one completed measurement batch for every declared stage; AwaitingAdjudication awaits gate evaluation, while Completed is terminal and requires both gate verdicts in the higher-level outcome join. Lifecycle status and terminal reason are included in the canonical ledger digest. The ledger validator enforces one-based contiguous attempt ordinals within each stage, monotonically ordered stages, unique attempt IDs and unique per-attempt cost receipt identities, and stable job-ID-to-stage mapping. It permits retries with the same payload digest as distinct attempt IDs, including idempotent resubmission attempts that legitimately resolve to the same Lab job ID within a stage. A completed stage counts one distinct completed job, not one per request retry; two distinct completed job IDs cannot both close one stage, and one job ID cannot be reused across stages. It uses the canonical `JobStatus` type for Lab jobs; a completed job must also link to a result-manifest digest validated by the existing API contract. Every accepted job additionally preserves an append-only status-observation sequence: one-based event index, nondecreasing observation time, canonical `JobStatus`, and exact response receipt/digest. The final status and receipt summary must match the last event; transitions cannot regress or rewrite a terminal state. A timeout retains the last queued/running observation, or an empty history when the client timed out before Lab acceptance. Repeated idempotent submissions may retain multiple request/response and cost records for the same job ID, but all attempts sharing that ID must bind the same exact request payload; completed attempts must also agree on the result manifest. Distinct completed jobs cannot both close a stage, and a terminal Failed/Completed job cannot be disguised as TimedOut/Aborted.

`AttemptLedgerV1::canonical_sha256()` returns a domain-separated SHA-256 over deterministic serialized ledger fields. **This is an integrity commitment only:** it does not authenticate the adapter, prove that no attempt was omitted, meter costs, or verify hidden truth. The future execution/receipt layer must authenticate the adapter identity and reconcile the complete ledger against the authoritative Lab API campaign ledger before calling the denominator complete.

Twenty-seven focused unit tests are authored for the new attempt-ledger module. Cost receipt identity must be unique per logical attempt, so one receipt cannot be reused to make multiple retries appear costed. The pre-existing manifest, Lab API and job-lifecycle tests remain in their original modules. This is still an offline contract crate: it performs no HTTP requests and does not execute AS-Bench campaigns.
