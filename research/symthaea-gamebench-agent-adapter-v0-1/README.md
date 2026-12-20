# Symthaea GameBench Agent Adapter v0.1

This crate connects the repository's actual public CognitiveLoopService to the candidate interface used by GameBench F6.

## What is genuinely Symthaea-driven

For each public F6 observation, the adapter:
1. formats the current position, visible gate state, switch availability and remaining budget as a cognitive-loop input;
2. runs CognitiveLoopService::cycle;
3. records prediction error, reasoning confidence, exploration signals, gate state, strategy telemetry, and the raw internal planner index;
4. reads the public consciousness snapshot (prediction confidence, trust flag, exploration urge, and ActionHint);
5. uses a frozen action-readout policy to decide whether to pay for the switch intervention.

This is a real cognitive-loop integration. The adapter does not invent a native GameBench action output: CycleResult has no F6 HiddenAction field. In particular, reasoning_plan_action is retained as raw telemetry and is never treated as a GameBench action index.

After the intervention, a separately declared visible-state router selects movement from the observed gate state and public 3x2 F6 map. Its output is tagged as adapter readout, not as an unmediated Symthaea motor command. The candidate's GameBench confidence remains None because Symthaea's internal confidence values are not calibrated probabilities of F6 task success.

## Matched control set

The runnable cohort example compares, on the same generated task IDs:
- symthaea_cognitive_gated: CognitiveLoopService signals gate the decision to use the switch; visible-state routing handles movement after a gate is observed.
- symthaea_cognitive_signals_ablated: the same CognitiveLoopService and route readout, but all exploration/seek-input/surprise/untrusted-prediction triggers are disabled and the exploration threshold is set to `f32::MAX`. Its fallback attempts blocked North, matching the no-experiment baseline's action trace while preserving the switch tile for later cycles.
- always_probe_visible_route: same evaluator interface and route readout, but always performs the switch.
- no_experiment: never probes.
- random_legal_seeded: reproducible random legal actions.

The within-Symthaea ablation is the cleanest test of whether the cognitive signals change intervention selection. Both Symthaea conditions still share the same public observation text and downstream visible-state router; only the cognitive-to-probe readout gate changes. This is a small deterministic smoke cohort, not a statistical claim.

This isolates the value of the cognitive loop's probe/uncertainty signal from the shared route readout. It is not a pure end-to-end game policy comparison: the movement readout is a declared deterministic adapter component.

## Reproduction

From the repository root:

```bash
cargo run --manifest-path research/symthaea-gamebench-agent-adapter-v0-1/Cargo.toml --example run_f6_symthaea_cohort

For a larger deterministic repeated-task cohort with 20 selected tasks per hidden-world category (North, East and OOD), pass `60`:
```bash
cargo run --manifest-path research/symthaea-gamebench-agent-adapter-v0-1/Cargo.toml --example run_f6_symthaea_cohort -- 60
```

The CSV includes per-decision mean latency, cognitive telemetry means, untrusted/surprise/gate-blocked cycle counts, raw Symthaea planner indices (left unmapped), and adapter action-readout sources. The 60-task run remains a single-map F6 repeated-task evaluation, not cross-family generalization or a sealed blind benchmark.
```

The example generates a deterministic 6-task balanced F6 smoke cohort (including the sealed no-gate OOD schedule), regenerates/audits its sealed evaluator artifacts, then executes four candidate systems per task. It prints task-level CSV. The evaluator's hidden truth and signing key are not passed through CandidateInput or CandidateFeedback.

## Determinism and limits

The adapter depends on Symthaea with its normal default-mind feature bundle enabled. The CognitiveLoopBuilder receives a fixed genesis phrase per item and uses the CfC temporal backend. Async training is disabled by the genesis builder path. The adapter is still stateful within an episode, then reconstructed on reset. Its action readout thresholds must be frozen before any benchmark comparison.

The current F6 environment has only one small map, two known switch effects and one OOD no-gate control. Twelve tasks are a smoke cohort, not a confirmatory benchmark. This adapter demonstrates a real executable integration, not general intelligence, consciousness, SOTA performance or causal-discovery superiority.

The evaluator runner is in-process. Production evaluation still requires a candidate/evaluator process boundary, externally managed signing keys, durable event checkpoints and canonical run-ledger integration. No physical safety or external assurance claim is made.
