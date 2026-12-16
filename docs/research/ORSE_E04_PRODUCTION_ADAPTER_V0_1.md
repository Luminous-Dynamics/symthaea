# ORSE E04 production EpisodicMemory adapter v0.1

**Status:** Implementation staged; exact-head Rust validation pending.  
**Implementation:** `crates/domains/symthaea-memory/examples/orse_e04_production_adapter.rs`.  
**Tracking:** [Symthaea #14447](https://github.com/Luminous-Dynamics/symthaea/issues/14447).  
**Reference evaluator:** [Symtropy PR #8061](https://github.com/Luminous-Dynamics/symtropy/pull/8061).

## Scope

This adapter runs the E04 record metadata through the real `symthaea-memory` APIs:

- `EpisodicMemory::store_if_significant` for admission.
- `EpisodicMemory::prune` for explicit threshold sweeps.
- `MemoryCoordinator::prune_memories` for the production metabolic-load threshold path.
- `EpisodicMemory::get_top_episodes` to inspect actual post-prune heap membership.
- `EpisodicMemory::sample_replay_batch` to observe whether sampling physically removes records.
- `bincode::serialize` to measure actual serialized Episode bytes.
- A separately labelled byte-matched survival-value top-k comparator.

It is an evaluation/example target only. No production memory policy is changed.

## Important production distinctions being tested

### Admission is not pruning

The default `EpisodicReplayConfig::psi_threshold` is 0.3. A record below that threshold is rejected before it can participate in later pruning. The fixture deliberately contains low-psi but uniquely useful records. The adapter reports admitted/rejected counts separately from later prune removals.

### Coordinator prune threshold is not a byte budget

`MemoryCoordinator::prune_memories` supplies the threshold `0.2 + 0.2 * metabolic_load`. The adapter runs metabolic loads 0.0, 0.25, 0.5, 0.75 and 1.0. It reports the resulting heap membership and serialized bytes. A threshold is not described as an equivalent memory budget.

### Capacity counter is not assumed to be physical eviction

The source currently increments `total_evicted` when `episodes.len() > capacity`, but the store path leaves the new episode in the heap. The adapter tests requested capacity, current heap length, reported eviction count and sample-batch behavior separately. It does not infer physical removal from `total_evicted`.

### Provenance is external to Episode today

`Episode` currently has no native `evidence_id`, provenance status, version authority, or verified-retrieval flag. The adapter therefore keeps an evaluator-side sidecar keyed by the unique fixture timestamp. It reports two views:

- **trusted evaluator view:** excludes records marked corrupt and deduplicates evidence IDs;
- **raw/untrusted view:** treats all stored records as eligible, exposing the effect of absent provenance enforcement.

Neither view should be mistaken for a native provenance-aware production retrieval API. Cryptographic lineage, authority, and evidence-dependency semantics remain Mycelix work under [#6917](https://github.com/Luminous-Dynamics/mycelix/issues/6917).

## Output

The CSV reports, per metabolic-load point:

- Brier and log loss under the frozen E04 task mixture;
- coverage, stale latest-version error, distinct evidence IDs per answer;
- corrupt-query answer rate in the raw/untrusted view;
- retained Episode count and actual serialized bytes;
- corrupt-record retention and obsolete-without-correction exposure;
- reported `total_evicted` and physical prune count.

The adapter uses 32 deterministic seeds and the same record metadata, seed generation and held-out task mixture as Symtropy E04 v0.1. Evaluator-only answers are not passed to `store_if_significant`, `prune`, or `MemoryCoordinator`.

## Reproduction

```bash
cargo fmt --check
cargo test -p symthaea-memory --example orse_e04_production_adapter
cargo run -p symthaea-memory --example orse_e04_production_adapter
```

The dedicated workflow is `.github/workflows/orse-e04-production.yml`. It must pass on the exact PR head with a source manifest, CSV digest and uploaded artifact before the adapter is called validated.

## Non-goals

- No production policy replacement.
- No claim that the external provenance sidecar is part of EpisodicMemory.
- No claim that different evidence IDs prove independence.
- No claim of real-world predictive superiority from this synthetic fixture.
