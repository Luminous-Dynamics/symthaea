# SCI-GRAMMAR-001 — finite shared-grammar reference slice

**Status:** Executable finite synthetic reference / benchmark diagnostic. Not a general grammar learner, not a physical theory, and not an SOTA result.

This package implements a deliberately small, exact-rational known-answer lane for the distinct question in Symthaea issue [#8919](https://github.com/Luminous-Dynamics/symthaea/issues/8919): can one compact operator grammar explain multiple training worlds and support a held-out composition, while rejecting heterogeneous worlds and abstaining when the observations do not identify a unique behavior?

## Why this belongs here

The repository already has complementary owners:

- Symthaea [#8487](https://github.com/Luminous-Dynamics/symthaea/pull/8487): general scientific-law discovery protocol and baseline registry.
- Symthaea [#8671](https://github.com/Luminous-Dynamics/symthaea/issues/8671) / [#8672](https://github.com/Luminous-Dynamics/symthaea/pull/8672): progressive discovery and reuse of intermediate laws.
- Symthaea [#8667](https://github.com/Luminous-Dynamics/symthaea/issues/8667), [#8669](https://github.com/Luminous-Dynamics/symthaea/issues/8669), [#8705](https://github.com/Luminous-Dynamics/symthaea/issues/8705), and [#8842](https://github.com/Luminous-Dynamics/symthaea/issues/8842): representation invariance, uncertainty/identifiability, transport across environments/interventions, and lineage/leakage.
- Symtropy [#2870](https://github.com/Luminous-Dynamics/symtropy/issues/2870) / [#2871](https://github.com/Luminous-Dynamics/symtropy/pull/2871): deterministic physical scenario/replay and finite active-intervention harnesses.

This package does not add a second PhysicsIR, general evaluator, symbolic-search service, or experiment-selection API. It is an independent tiny reference lane for the shared-grammar estimand; it is intended to be composed with the existing owners above.

## Model class

- Exact arithmetic: Python Fraction only.
- Variables: x, y.
- Constants: -1, 0, 1.
- Operators: add, mul, neg, abs.
- Maximum AST depth: 2.
- Candidate expressions: 2,165, exhaustively enumerated and structurally deduplicated.
- Training observations per ordinary world: 25 points on {-2,-1,0,1,2}².
- Held-out evaluation observations: 16 points on {-3/2,-1/2,1/2,3/2}².

The synthetic code length is explicit and intentionally simple: two units per declared grammar production and one unit per AST node in each world program. Independent per-world code length pays two units for each used operator in each world. This is a benchmark-specific cost model, not an assertion that it is a universal or physically privileged MDL code.

## Information-flow contract

The inference function accepts only ObservationTask values containing:

- world identifier;
- split label;
- input points;
- observed outputs.

The inference input type has no truth expression field. The evaluator-side World fixture stores the generating expression, but only the task_from_world observation projection is sent into inference. Held-out evaluation receives its evaluator truth as a separate argument after grammar selection. Ambiguous minimum grammars are not arbitrarily reduced to the first candidate for held-out scoring.

**Important disclosure:** this is a public known-answer reference lane. The generator source contains the evaluator truths. Excluding the truth AST from the policy-visible object tests the function boundary, not a hostile-process security boundary. It is not a sealed benchmark and must not be used to claim contamination-resistant or secret-evaluator performance.

## Required behaviors

1. Shared positive: two training worlds use add and add+mul; a third world composes them in a held-out arrangement. The selected shared grammar is add,mul with two synthetic description units saved over independent coding; the held-out finite composition is recovered.
2. Heterogeneous negative: training worlds use unrelated add and abs rules. The common grammar has no code-length advantage; a held-out mul world is outside the selected grammar support.
3. Non-identifiability negative: sparse observations make the product rule observationally equivalent to multiple candidates on the declared finite audit domain. The correct status is non_identifiable, not a forced singleton.
4. Candidate-support negative: a training-world law deeper than the bounded candidate grammar yields candidate_support_failure.
5. Ambiguous grammar negative: if multiple minimum grammars remain, held-out evaluation is skipped rather than choosing an arbitrary grammar.

## Run

From this package directory, execute:

    python -m unittest -v test_shared_grammar_reference.py
    python shared_grammar_reference.py --out result.json

There are no third-party dependencies. The result.json receipt binds the reference script SHA-256 and a deterministic result digest. Re-running the same source produces byte-identical output.

## Claim ceiling and next gates

This reference proves only that the small, declared finite algorithm/oracle behaves as its tests specify. It does not establish:

- scalable grammar induction;
- discovery of arbitrary hidden productions;
- generalization beyond this finite operator vocabulary;
- coefficients, dimensions, differential equations, stochastic dynamics, or quantum semantics;
- superiority over PySR, CoSR, Deliberate Evolution, AI Feynman, ERBench, NewtonBench, or any other external baseline;
- a shared grammar of real physical laws;
- Chain Theory's quantum ontology or its fine-structure-constant interpretation.

Next gates: independently implement this exact reference in Rust; add at least six structurally distinct grammar families; add coefficient and parameter estimation only as a separately scored track; add heterogeneous and non-identifiable controls across all families; define matched baseline and compute budgets; then reproduce compatible external benchmarks under their original protocols. Keep public reference, sealed evaluator, and real-world scientific cases as separate tiers.


## External baseline protocol

See [SCI_GRAMMAR_001_EXTERNAL_BASELINES_V0_1.md](../../../docs/research/SCI_GRAMMAR_001_EXTERNAL_BASELINES_V0_1.md) for the comparison plan covering DiscoverPhysics, LLM-SRBench, Deliberate Evolution, EurekaBench, FrontierPhysics, PySR and independent/hierarchical baselines. No external runs or SOTA comparison have yet been performed.
