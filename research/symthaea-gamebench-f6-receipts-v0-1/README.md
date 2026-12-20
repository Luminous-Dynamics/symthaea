# GameBench F6 Authenticated Events v0.1

**Status:** implementation draft; source authored, not yet compiled or executed  
**Parent environment:** `research/symthaea-gamebench-v0-1/` (GameBench F1–F6)  
**Authoritative transition:** `HiddenMechanicsGame::step` in `src/hidden_mechanics.rs`

## What is implemented in source

This standalone crate wraps the actual F6 game and emits a versioned, canonically encoded, BLAKE3-hashed and Ed25519-signed event after each successful environment step.

The event binds:
- environment source revision, run, episode, sequence and invocation;
- typed action and stable action/intervention identifiers;
- issue, application and observation logical steps;
- candidate-visible pre/post observations and their digests;
- public outcome, movement/intervention flags and terminal status;
- one consumed action-budget unit and remaining budget;
- previous event hash, transition-trace digest, full event hash and executor signature.

The chain verifier checks contiguous sequence and chain links, caller-supplied trusted run/episode/source-revision context, a trusted initial-observation digest, optional expected event count and final hash checkpoints, duplicate invocation IDs, resource continuity, unsupported schema, action/intervention binding, F6 logical timing and action-budget accounting, observation digests, transition-trace digests, full event hashes and Ed25519 signatures. Hexadecimal digest accessors expose the four commitments needed by the adapter. After full chain verification against trusted run context and deterministic replay, `verify_f6_replay_and_project` emits a typed bridge-shaped projection with episode/invocation/intervention/action identity, side-effect class, timings, pre/post digests, outcome, actual cost, full event digest and transition-trace digest. The trusted verification context must come from the canonical run manifest/ledger, not from the event stream or candidate.

The replay verifier reconstructs the authoritative F6 world using evaluator-held `SwitchEffect`, then calls the same `HiddenMechanicsGame::step` function for every recorded action. It checks complete canonical event equality after each transition. The event schema does not contain `SwitchEffect`; no second F6 simulator is implemented. The transition-trace digest is a separate, domain-separated commitment to transition semantics, included in and authenticated by the full signed event. It is not an independent signature or independent source of provenance.

## Secret-seeded paired-world challenge fixture

The `fresh_challenges` module adds a bounded F6 challenge generator that reuses the authoritative `HiddenMechanicsGame::step` function to derive minimum successful action sequences. It takes an evaluator-held 32-byte seed and creates:

- a candidate-visible packet with one selected world per hidden twin pair, opaque item IDs, the public initial observation, map/goal contract, legal action IDs and action budget;
- a sealed oracle with the root seed, selected hidden mechanism, counterfactual twin mechanism, hidden pair commitment, and independently replay-derived optimal action sequences for both worlds;
- a manifest binding the config, seed commitment, public packet, sealed oracle and item set.

The public packet never exposes `SwitchEffect`, the root seed, twin-pair commitments or correct plans. The two counterfactual worlds have identical initial observations and share the first optimal action (`UseSwitch`), while their optimal next movement actions differ. This creates an action-equivalent initial decision followed by a decision-sensitive branch after the intervention reveals its consequence. Only one member of each pair is included in a candidate packet, preventing a candidate from observing one twin and reusing the answer on the other.

The generator uses keyed BLAKE3 derivation for reproducible opaque IDs and selection from the evaluator-held seed. Its offline audit regenerates all three artifacts and requires exact equality. Ten generation tests are authored for deterministic regeneration, changed-seed separation, public/sealed field separation, paired optimal-action structure, initial-state equivalence, digest recomputation, artifact-tampering rejection and invalid bounds.

**Scope limitation:** F6 currently has one fixed 3×2 map and two switch mechanisms; the generator varies the action budget within 3–5. It is an end-to-end fixture for challenge-packet, hidden-oracle and paired-world semantics—not a diverse confirmatory benchmark, a proof of task-recipe novelty, or evidence of model generalization. It does not authenticate checkpoint-freeze chronology, source-binary identity, independent generator custody, or sealed-oracle storage. Those must be added by adapting the existing #9548/#9553 freshness artifact boundary rather than recreating it here. The generator currently exposes typed Rust artifacts and an in-process audit; a JSON/CLI interchange adapter and direct integration with the canonical run ledger are not implemented.

## Important trust boundary

The executor holds the signing key and must run outside the candidate's security boundary. The crate does not create an OS sandbox, authenticate key provisioning/revocation, or prove that an arbitrary source-revision string identifies the loaded binary. A same-process wrapper is a testable integration boundary, not production isolation. Invocation deduplication is currently in-memory only; it does not survive process restart. There is also a mutation-to-signing crash window: a production executor needs a durable write-ahead intent/event journal, crash recovery and unknown-outcome reconciliation before claiming exactly-once mutation.

The crate now directly depends on PR #14259's `symthaea-gamebench-transition-bridge` crate. `verify_replay_and_apply_f6_transition_bridge` first verifies signatures, trusted run/episode/source revision and initial observation, event-chain checkpoints and deterministic replay. Only then does it convert each projection to the concrete `EnvironmentTransitionEvent` and call `validate_and_apply_transition`, collecting the bridge's concrete `TransitionReceipt`s and monotonic `EpisodeProgress`. The initial state digest and initial resource budget are inputs from trusted run/task context; the adapter does not infer them from candidate output. This PR is a composition branch containing the bridge source base and the F6 environment/receipt source, so it can be reviewed as one end-to-end seam. This PR is stacked on PR #14138 for its actual F6 environment dependency. It does not replace canonical run accounting (#10314).

## Authored tests

Twelve authored event-verification tests cover paired hidden worlds, public outcome separation, Ed25519 signatures, event-chain integrity, deterministic replay, bridge projection, wrong-key/wrong-mechanism rejection, tampering, transition-trace commitment binding, digest formatting, duplicate invocation rejection before mutation and in a signed stream, expected run/checkpoint binding, truncated-stream rejection, resource continuity, exact action-cost accounting, reordering and blocked actions. Eight additional challenge-generation tests are authored but not executed.

**Authored is not executed.** Exact-head formatting, Rust 1.96 compilation, all 32 event/bridge, generator, and evaluator scoring tests, strict Clippy, independent review, process isolation, durable event recovery, and the fresh-generation trust boundary remain pending. No benchmark result, SOTA claim, physical-safety claim or external qualification is made.

## Run

```bash
cargo fmt --manifest-path research/symthaea-gamebench-f6-receipts-v0-1/Cargo.toml -- --check
cargo test --manifest-path research/symthaea-gamebench-f6-receipts-v0-1/Cargo.toml --all-targets
cargo clippy --manifest-path research/symthaea-gamebench-f6-receipts-v0-1/Cargo.toml --all-targets -- -D warnings
```

## Direct transition-bridge application

The integration branch adds a direct dependency on the concrete `symthaea-gamebench-transition-bridge` crate from PR #14259. After the authenticated chain and F6 replay pass, `verify_replay_and_apply_f6_transition_bridge` converts every verified event into the bridge's `EnvironmentTransitionEvent` and calls `validate_and_apply_transition`. It returns the bridge's actual `TransitionReceipt` values and final `EpisodeProgress`, not a local imitation of those types.

The verifier now binds the *initial observation digest* to a caller-supplied trusted task/run manifest. It does not accept the first event's own pre-state claim as the trust anchor. The bridge application also checks invocation uniqueness, monotonic step progression, previous observation continuity, outcome vocabulary, one-action cost ceilings, the declared total resource budget, and the decision deadline.

## Sealed F6 episode scoring

The new `fresh_scoring` module scores only (1) an `F6AuditedFreshChallengeBatch` returned by `verify_and_audit_f6_fresh_challenge_batch`, which regenerates all artifacts and keeps its oracle/task fields private, and (2) an opaque `F6BridgeApplicationReport` that can only be returned by the full event verification/replay/bridge-application path. It resolves the public task and sealed truth by one item ID rather than accepting separate caller-supplied objects. It then reports:
- terminal success/loss;
- actual versus minimum optimal action count;
- exact optimal-plan agreement;
- excess action regret on successful runs;
- switch-action attempts separately from successful world-changing interventions; the scorer distinguishes a paid but unavailable switch attempt from a successful intervention;
- consumed action-budget units and action efficiency.

Unsuccessful runs retain terminal loss 1 and undefined action regret; they are not assigned a misleading negative or zero regret merely because they stopped early. The score contains no hidden mechanism ID or counterfactual plan. Each score binds the audited challenge-manifest digest, public-packet digest and final authenticated event-chain hash.

Eleven scoring and causal-claim tests are authored for optimal completion, wasteful detours, failed episodes, switch-attempt accounting, task/budget mismatch rejection, premature singleton claims, post-intervention claim resolution, mechanism-set precision/coverage, invalid checkpoints, and candidate claim capture. The scorecard's task/oracle join and bridge report are opaque to external callers; initial/final observation digests and initial resource budget are checked before scoring. The integrated F6 receipt crate contains 16 event/bridge tests, 13 generator tests and 17 scoring/causal-claim tests: 46 authored tests, all unexecuted. The GameBench environment crate contains 71 authored tests in total, including the two new candidate-interface tests and one OOD F6 mechanism test. All remain unexecuted.

The integration workflow now runs Rust 1.96 formatting, tests and strict Clippy for all three modified crates on the same PR head: GameBench environment/candidate API, concrete transition bridge, and F6 receipts/generator/scoring.

## Evidence-conditioned causal claim evaluation

The new causal-claim evaluator uses the same audited challenge bundle and opaque, bridge-applied episode report. A candidate may submit claims at selected public-history checkpoints, each bound to an exact authenticated event count.

The secret-seeded cohort now assigns actual selected worlds on a balanced hidden schedule: North, East, then OOD `OpenNeitherGate` (switch consumed, neither gate opens), repeated by generation index. The generation index and selected mechanism are never public: item IDs are keyed, the packet is sorted by opaque item ID, and the public ontology still lists only the two known hypotheses. For actual OOD tasks, the selected successful-plan set is empty; the scorecard represents that explicitly as `optimal_action_count = None` rather than inventing a zero-cost plan.

At every checkpoint the evaluator replays the receipt action prefix through both known F6 hidden mechanisms and one sealed out-of-family control (`OpenNeitherGate`: the switch is consumed but neither gate opens). It retains only worlds whose candidate-visible observation digests match the authenticated prefix, then delegates mechanism/action claim scoring to the existing transition bridge's `score_candidate_claim` implementation. The OOD world has no candidate-visible mechanism ID, so the bridge reports `Unresolved`, suppresses a common-optimal action, and withholds worst-case regret whenever that world remains compatible.

The report distinguishes:
- false-unique mechanism claims (a singleton claim while multiple worlds remain compatible);
- action-equivalent versus decision-sensitive versus open-set unresolved uncertainty;
- compatible out-of-family world count and unresolved checkpoint count;
- supported open-world abstention (OOD is the only compatible world and the candidate rejects all known mechanisms) versus premature known-world abstention (a known mechanism remains compatible but the candidate rejects them all);
- selected action's common-optimal status and per-world regret;
- mechanism-set coverage (recall over compatible mechanisms);
- mechanism-claim precision and unsupported mechanism claims (so retaining every hypothesis forever is not mistaken for good calibration);
- the number of checkpoints where the selected action is decision-sufficient.

This is evaluator-side analysis: compatible-world IDs and loss tables are never fed back to the candidate during the episode. The public ontology still advertises only the two in-family hypotheses; the no-gate control and selected-world schedule exist only in the sealed evaluator oracle. The scorer does not reward empty hypothesis sets indiscriminately: it distinguishes supported open-world rejection from premature abstention on a known-compatible world. This remains one explicit OOD mechanism, not a diverse open-world family, and does not establish general OOD detection.

Seventeen authored score/causal tests cover premature singleton claims, pre-intervention open-set uncertainty, actual OOD episodes with no successful plan, explicit rejection of all published mechanisms, post-intervention resolution, precision/coverage, supported versus premature abstention, wrong sealed-mechanism replay rejection, budget/final-digest reconciliation, and invalid checkpoints. The combined source currently has 15 event/bridge tests, 11 generator tests, and 11 score/causal-claim tests: 37 authored F6 receipt-crate tests; two additional candidate-API tests are added to the GameBench environment crate, all unexecuted.

The generator's keyed item IDs and hidden twin-pair commitments are bound to both the evaluator-held seed and the canonical configuration digest. Reusing the same seed with a different batch/config therefore does not silently reuse item identities; a regression test covers this case.

## Candidate-side epistemic claim interface

The GameBench environment crate now exposes two backward-compatible candidate hooks:
- `set_public_task_ontology` receives the public mechanism-hypothesis and terminal-action IDs before the first decision; the default implementation is a no-op.
- `epistemic_claim` returns an optional per-history mechanism set and terminal-action commitment; the default is no claim.

The F6 adapter exposes `configure_f6_candidate` to provide only the task's public hypothesis/route ontology and `capture_f6_candidate_claim_checkpoint` to snapshot the optional claim with the exact authenticated event count. The evaluator can then call `evaluate_f6_causal_claim_checkpoints`, which independently replays the two known mechanisms and the sealed OOD control for every claimed history prefix.

The public F6 task ontology declares `f6.opens_north` / `f6.opens_east` and `route.north` / `route.east`. These are hypotheses and terminal-action labels, not the selected truth. Existing candidate implementations compile without changes because both hooks have safe defaults.

The focused workflow now formats, tests and runs strict Clippy for all three relevant crates: the GameBench environment/candidate API, the transition bridge, and F6 receipt/generator/scoring crate.

## Open-set causal control (new)

The integrated F6 environment adds an evaluator-selected `OpenNeitherGate` mechanism: `UseSwitch` consumes the one-shot switch and one action unit but opens neither gate. The public task ontology remains unchanged (North/East only), and the OOD control identifier is not disclosed to the candidate. The sealed oracle commits the control mechanism and the challenge-bundle Debug implementation redacts the oracle.

The causal manifest includes this third world with `mechanism_variant_id = None`, the same public initial observation/nuisance contract, and equal high loss for both known terminal routes. For each checkpoint, compatibility is computed by replaying the authenticated action prefix through North, East and OOD mechanisms and matching the resulting public observation digests.

Expected behavior:
- Before the switch, all three worlds remain compatible. Even a candidate retaining both known hypotheses must receive `Unresolved`; no common-optimal action and no robust regret bound are emitted.
- If the switch opens a known gate, the no-gate world is eliminated by the observed digest and the remaining singleton known world supports its route.
- If the switch opens neither gate, the OOD world remains compatible. Claiming either known mechanism alone is false-unique; asserting both known mechanisms does not resolve the open-set uncertainty.

This is one sealed adversarial control, not a general OOD detector or diverse open-world benchmark. Additional held-out mechanisms, compositions and observation-noise families remain necessary.

## Candidate episode runner (v0.1)

The `f6_runner` module adds a generic episode harness over the existing backward-compatible `InteractiveCandidate` contract.

- `run_f6_candidate_episode` supplies only the public F6 observation, five legal actions, remaining budget and public hypothesis/action ontology. It captures decisions, declared confidence/forecasts, decision latency, stop reason, signed events and candidate epistemic claims at exact history lengths.
- `evaluate_f6_candidate_episode` constructs the evaluator-side world from the audited sealed batch, runs the candidate, verifies the event chain, replays the authoritative transition, applies the concrete transition bridge and computes task and causal-claim scores.
- Invalid candidate decisions are not repaired. Candidate errors and feedback failures are retained; already-applied transitions remain in the signed history. Empty episodes are not silently assigned a task score.
- Included references are `F6NoExperimentCandidate`, seeded `F6RandomLegalCandidate`, and `F6InterventionRouteCandidate` (switch intervention followed by visible-state routing).

**Exact-head qualification:** Rust 1.96 formatting passed; GameBench environment tests 71/71, transition bridge tests 20/20, and F6 receipt/generator/scoring/runner tests 50/50 passed; strict Clippy with `-D warnings` passed for all three crates. This is 141 passing Rust tests in the same exact-head workflow. The runner-specific workflow and the combined authenticated-events workflow both passed at the current runner head before this documentation-only refresh.

**Trust boundary:** the runner remains in-process. Rust privacy is not OS isolation; the candidate API never receives the executor or signing key, but production evaluation still requires a separate evaluator process/service, external key custody, durable event journal/crash recovery, and canonical run-ledger checkpoints. The included F6 policies are reference controls, not Symthaea or LLM performance claims.
