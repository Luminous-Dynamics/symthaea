# SCI-GRAMMAR-001 — first exact reference results

**Date:** 2026-12-17  
**Status:** local execution evidence for a finite synthetic reference only.

## Result

- Candidate ASTs enumerated: 2,165.
- Common-grammar fixture: selected add,mul; synthetic description savings: 2 units; held-out composition: recovered.
- Heterogeneous fixture: no shared-grammar compression advantage; held-out mul world: grammar-support failure.
- Sparse observational-equivalence fixture: non_identifiable; no forced singleton.
- Too-deep target fixture: candidate_support_failure.
- Ambiguous minimum-grammar control: held-out scoring skipped.
- Unit tests: 15 passed, 0 failed.

The positive and negative fixtures are evaluator-known and source-visible. They are not a sealed blind test and are not evidence of real-world law discovery.

## Methodological contribution

The key improvement over the initial prototype is a typed information-flow boundary. The grammar inference function accepts ObservationTask, which contains only the world ID, split, points and outputs. The evaluator's World.truth expression is projected into observations before inference and is passed separately to held-out scoring. The test suite asserts that ObservationTask has no truth field and that ambiguous grammar minima are never resolved by arbitrary list order.

## Exact test command

From the package directory:

    python -m unittest -v test_shared_grammar_reference.py
    python shared_grammar_reference.py --out result.json

The receipt records the reference-script SHA-256 and a deterministic result digest. A second execution was compared byte-for-byte with the first.

## Interpretation

This validates a small finite reference lane and its information-flow guardrails. It does not test the Symthaea Rust implementation, Rust parity, CI, external baselines, the continuum limit, or physical phenomena. No SOTA claim is made.
