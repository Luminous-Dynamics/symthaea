# CMAQ-061 — Previsible learned representations

This crate supplies a bounded unary encoder primitive for sequential conditional paired monitoring. It is intentionally separate from C058/C059 and does not claim a complete end-to-end learned e-process.

## Contract

For pair t, the encoder state `theta_t` is frozen before observing `(X_t,Y_t)). The same unary map is applied separately to both responses:

`h_t^X = clip_B(g_{theta_t}(X_t))`, `h_t^Y = clip_B(g_{theta_t}(Y_t))`.

Under direct conditional paired equality and measurability of `theta_t` with respect to the full pre-pair filtration and current pre-pair covariate, the transformed difference is conditionally centered. A parent betting layer may therefore construct its bounded predictable factor from this difference.

The API separates:
1. `encode_pair`: transform current X/Y with the current frozen version; no mutation.
2. `prepare_next_version`: stage a candidate version from the symmetric pair mean; no mutation.
3. Parent evidence commit.
4. `commit_after_evidence`: invoke the parent evidence-commit callback first; only if it succeeds does the encoder version advance. A rejected callback leaves the encoder unchanged.

The update rule in this first implementation is a bounded deterministic Hebbian-style adaptation using only the unordered pair mean. It is a research baseline, not claimed to be an optimal learned representation. Its value is that it exercises the predictability boundary with a small, auditable implementation.

## Validity limits

- This crate does not itself create an e-process; the parent must use a predictable bounded direction, positive factor, and correct null theorem.
- The same unary map must be applied to X and Y. Arbitrary joint pair encoders are outside this contract.
- No current-pair information may affect the factor applied to that same pair. Staged updates are only eligible for the next pair.
- The deterministic output clipping gives a hard norm bound, but clipping may collapse directions and reduce power; clipping rates must be reported.
- The encoder's input preprocessing, parameters, version, digest, optimizer/update rule, and update order must be bound into the parent policy trace.
- The current online update uses both X and Y symmetrically. It does not guarantee that representation adaptation improves power; it only preserves the conditional-centering argument under the stated null.

## Tests

Deterministic tests cover same-map use, pair-order sign symmetry, pair-order-invariant next-version updates, output norm clipping, non-mutating preparation, version commit/replay rejection, sequence monotonicity, and invalid/non-finite inputs.

## Qualification still required

No local Rust compiler was available during authoring. The exact-head workflow runs formatting, tests, and strict Clippy. A concrete C061-to-C058 adapter and parent-commit tests are now present below; the exact-head workflow must still compile and execute them. The standalone encoder API still needs a future negative control wired through the production parent transaction coordinator that deliberately attempts to use the staged next version on the current pair.

The next benchmark should compare fixed Fourier, fixed random neural, and previsible-adaptive encoders on identical streams. Report null calibration, power, restricted delay, clipping rate, feature compute, update cost, memory, and worst-family regressions. Do not claim SOTA based on this API or synthetic wiring tests.


## Pair-bound evidence receipts

The crate now exposes an additive receipt-bound path:

1. `encode_pair` binds sequence, ordered raw-pair digest, encoder version/digest and the exact encoded payload digest.
2. `prepare_next_version_for_pair` revalidates the raw and encoded payloads before staging the next version.
3. `commit_after_evidence_receipt` sends a typed request to the parent evidence adapter and advances only when the returned receipt echoes sequence, raw/encoded pair digests, current encoder identity and staged next-version digest, and contains valid factor/trace SHA-256 digests.

Tests cover raw-pair substitution, encoded-payload tampering, mismatched parent receipts, and attempts to use the receipt path with an unbound update. The older boolean callback remains as a compatibility/testing path; parent integrations should use the typed receipt method.

The receipt is an identity-binding contract, not a digital signature. The parent adapter must only return it after the parent-state transition commits, and must source factor/trace digests from that committed state. The C061→C058 adapter currently confirms an in-memory C058 state transition; it does not persist a database record or crash-safe checkpoint. Durable restart/recovery requires a separate persistence adapter.


### Uncertain parent outcome

The receipt-bound path now quarantines the encoder if the parent callback returns an ambiguous error or a receipt that does not echo the exact request. This is necessary because the parent may already have committed its in-memory evidence state before returning a malformed/mismatched receipt. The encoder remains at its previous version and refuses further encode/stage/commit calls until an explicit reconciliation process restores a shared checkpoint.

Only `EvidenceCommitRejected` is treated as an explicit no-commit result that does not quarantine. Parent adapters must use that variant only when they can guarantee that no evidence mutation occurred.


## Context-bound C058 integration

The receipt identity now includes the pre-pair context covariate Z as well as the raw ordered X/Y pair. The additive APIs are:
- `encode_pair_with_context(sequence, z, x, y)`;
- `prepare_next_version_for_contextual_pair(encoded, z, raw_x, raw_y, ...)`.

The existing `encode_pair` and `prepare_next_version_for_pair` remain compatibility wrappers for an empty context. Context substitution is rejected.

The new `integration` module provides `EncoderRenewalMonitor`, a concrete C061-to-C058 adapter. It applies the frozen encoder to X/Y, sends the original context and encoded responses through the C058 capital-renewal process, binds the returned factor-batch digest and a parent update digest into an `EvidenceCommitReceipt`, and advances the encoder only after the receipt matches. The receipt trace covers C058 policy/manifest identity, policy trace, factor batch, global mixture state, restart prior/posterior state, kernel wealth/posteriors and per-expert factors.

C058's code stages its child C057 policy and all restart/posterior calculations before calling `commit_prepared`; that method checks every fallible precondition before mutating, and then C058 performs only already-staged in-memory assignments. Therefore a returned C058 error is treated as an explicit pre-commit rejection for this implementation. The adapter does not claim crash-safe durability. Any other adapter error after a possible parent commit is treated as uncertain by the encoder's receipt path and quarantines it.

Integration tests exercise a successful C058 commit and encoder advance, plus a rejected pair ID that leaves both parent and encoder at sequence zero. These are source-level tests awaiting exact-head Rust validation; they are not a compiled/pass claim.


### Persistence boundary and crash recovery

The C061→C058 adapter currently demonstrates an in-process two-state commit protocol: C058 commits its staged monitor state, then returns a content-bound receipt, after which C061 advances the encoder. This is **not** a durable transaction. It does not write an append-only event log, database transaction, fsync'd checkpoint, or remote replicated record.

For production, an external persistence adapter must atomically record (or provide a recoverable prepare/commit protocol for):
- parent sequence and factor-batch/evidence-trace digest;
- source/context/raw/encoded pair identities;
- previous and next encoder version/digests;
- C058 policy/manifest and mixture state checkpoint digest;
- the receipt itself.

After a crash or ambiguous write result, the combined monitor must remain halted until persisted parent sequence/trace and encoder checkpoint version/digest are reconciled. Never infer that an in-memory receipt is durable merely because its SHA-256 fields are well-formed.


## Replayable C058 evidence journal

The integration module now includes:
- `EvidenceJournal`, an append-only journal adapter contract;
- `JsonlEvidenceJournal`, a single-writer JSONL implementation that serializes each transaction, flushes and calls `sync_all` before returning success;
- `EncoderRenewalJournalEntry`, retaining the exact raw context, ordered X/Y pair, encoder pre-state identity and typed C058 receipt;
- `JsonlEvidenceJournal::read_all` for strict bounded parsing;
- `EncoderRenewalMonitor::observe_pair_with_journal` to persist the parent receipt before advancing the encoder;
- `EncoderRenewalMonitor::replay_verified` to rebuild a fresh genesis monitor by re-running the encoder and C058 and requiring exact receipt equality.

Example:

```rust
let mut journal = JsonlEvidenceJournal::open("evidence.jsonl")?;
monitor.observe_pair_with_journal(
    sequence, pair_id, context, raw_x, raw_y, &mut journal
)?;
let entries = JsonlEvidenceJournal::read_all("evidence.jsonl")?;
let mut recovered = EncoderRenewalMonitor::new(genesis_encoder, genesis_parent, rate, step)?;
recovered.replay_verified(&entries)?;
```

If append/flush/sync reports an uncertain outcome after C058 has committed in memory, C061 quarantines the encoder. The combined monitor must not be reused; recover by constructing fresh genesis state and replaying the journal. A mismatched journal receipt similarly quarantines replay.

This is local single-writer filesystem journaling, not a replicated consensus log, database transaction, or hardware-independent durability guarantee. The current replay path starts from the same registered genesis encoder/C058 configuration and replays the complete journal; checkpoint compaction and replicated journal storage remain future work.


### Journal integrity chain

Every JSONL event is wrapped in a versioned envelope containing the previous record SHA-256 and a domain-separated digest of the envelope with its digest field cleared. `JsonlEvidenceJournal::open` and `read_all` verify the entire chain, and `head_sha256()` exposes the latest chain head for an external trusted checkpoint or signature.

This detects modification, reordering, insertion and deletion of interior records. A complete truncation of the final tail cannot be detected from the remaining file alone; pin the expected journal head/sequence in a separate signed run manifest, remote checkpoint or independent audit store. The journal is single-writer; concurrent writers are not supported.


### Externally pinned recovery checkpoint

The journal now exports `RenewalJournalCheckpoint`, containing the record count and hash-chain head plus the encoder version/digest, C058 parent sequence and full C058 state digest. The C058 state digest covers the kernel prior inventory, restart wealth arrays, cumulative factor wealth, inverse-prefix sums, future-start mass, mixture wealth/threshold, quarantine state and child C057 manifest/policy/trace identities.

Use `create_journal_checkpoint` after a successful journaled run and retain its serialized bytes in a separately trusted location (signed manifest, remote append-only store or independent audit domain). Recovery should read the journal, replay from the exact genesis configuration using `replay_verified_checkpoint`, and only resume when both replayed monitor state and the reopened journal head/count match the external checkpoint.

A journal whose final line has been removed can still be internally hash-chain-consistent. The external checkpoint is what detects that tail truncation. Checkpoint mismatch quarantines the partially replayed combined monitor. The checkpoint itself is content-bound but not signed by this crate; the caller supplies the independent signature/custody mechanism.
