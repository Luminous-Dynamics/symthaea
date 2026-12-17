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


## Exact-head validation and production-path results (2026-12-16)

The revised adapter passed exact-head workflow [49718874153](https://github.com/Luminous-Dynamics/symthaea/actions/runs/49718874153) on the current PR head `a76b23bb9f9ee4b97eaf399899facab93944e1c8`:

- Adapter-local Rust 1.96.0 format check: passed.
- Unit tests: **9 passed, 0 failed**.
- Release adapter execution: passed.
- Results CSV digest and receipt upload: passed.
- Artifact ID: `16963075840`.
- Artifact digest: `860044698f6edd6e3f4a04fc83f1ffa68404a6a5cbb5381806b8116195b983f5`.
- Results CSV SHA256: `ddb0631990a1b018b6fae052333e55bbeb4bbe560e64386d47313a1604d7c08c`.
- The workflow checked out merge commit `1d491c002a0c307b1b48c972db0f338857df377d`, which contains the exact PR head listed above plus the base branch.

### Production-default admission: psi threshold 0.3

All five metabolic-load settings produced the same admission state:

| Coordinator load | Prune threshold | Admitted / rejected | Retained | Brier (trusted) | Stale-version error | Corrupt retained |
|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 0.20 | 6 / 5 | 6 | 0.50920 | 1.00 | 1 |
| 0.25 | 0.25 | 6 / 5 | 6 | 0.50920 | 1.00 | 1 |
| 0.50 | 0.30 | 6 / 5 | 6 | 0.50920 | 1.00 | 1 |
| 0.75 | 0.35 | 6 / 5 | 6 | 0.50920 | 1.00 | 1 |
| 1.00 | 0.40 | 6 / 5 | 6 | 0.50920 | 1.00 | 1 |

The admission gate rejects five records before pruning: the low-psi unique direct fact, both XOR components, the low-psi version-2 correction, and the replayed copy. This is the key production-path result: the correction is not merely pruned later; it never enters the memory store. The old high-salience version remains, so the latest-version error is 1.0 on this task family. The trusted evaluator excludes the corrupted record and abstains on corrupted-evidence queries; the raw/untrusted evaluator answers every corrupted-evidence query from the retained poisoned record (rate 1.0), exposing the absence of native provenance enforcement.

### Admission-bypassed diagnostic: isolate the coordinator prune threshold

This is not the production default. It sets `psi_threshold=0.0` to admit all 11 fixture records, then exercises the actual coordinator threshold:

| Coordinator load | Prune threshold | Retained | Brier (trusted) | Stale-version error | Corrupt retained | Physically pruned |
|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 0.20 | 7 | 0.12520 | 0.00 | 1 | 4 |
| 0.25 | 0.25 | 7 | 0.12520 | 0.00 | 1 | 4 |
| 0.50 | 0.30 | 6 | 0.50920 | 1.00 | 1 | 5 |
| 0.75 | 0.35 | 6 | 0.50920 | 1.00 | 1 | 5 |
| 1.00 | 0.40 | 6 | 0.50920 | 1.00 | 1 | 5 |

At the 0.30 threshold the low-salience correction is removed and the high-salience obsolete version survives. This is a second, independent loss mechanism after admission gating. The raw/untrusted Brier scores are 0.16072 at loads 0.00/0.25 and 0.54472 at loads 0.50–1.00; raw corrupted-query answer rate remains 1.0 because the corrupted record survives every threshold tested.

### Counter semantics correction

The `total_evicted` field is a cumulative counter that is incremented by both the capacity-overflow path in `store_if_significant` and explicit removals in `prune`. It is therefore not a pure capacity-eviction counter. The adapter records it before and after pruning and asserts that the delta equals the returned physical prune count. Separately, the capacity-4 test demonstrates that 7 over-capacity increments can coexist with 11 physical heap entries; `sample_replay_batch` returns clones and does not physically delete them.

These results are a synthetic production-API diagnostic, not evidence that every task workload behaves this way. They do identify two concrete design questions for Symthaea: whether admission should be task-/information-aware rather than solely psi-thresholded, and whether capacity and eviction statistics should reflect actual physical storage semantics. Do not change the production policy until matched task performance, write/read costs, and safety/lineage controls are evaluated.
