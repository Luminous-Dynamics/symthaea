# EQC Meta-Reference Evaluator v0.1

**Status:** standalone contract evaluator and synthetic fixture. It does not independently qualify a system or authenticate benchmark evidence.

## Purpose

Evaluate the structural and logical consistency of an EQC benchmark meta-report:

- reference-pass / no-op-fail task inclusion;
- adjudicated positive and negative denominators;
- zero false-qualified outcomes in the supplied negative cases;
- complete detection of seeded critical-invariant mutations;
- evaluator-key isolation checks;
- always-deny, always-allow and always-abstain controls;
- explicit covered, uncovered and unknown strata;
- bounded claim scope;
- source/time/environment/mechanism holdout declarations, hidden labels and zero declared train/test overlap.

The result is either `CONTRACT_VALID_FOR_EXTERNAL_REVIEW` or `NOT_REVIEW_READY`. Both result forms are checked against the versioned output schema, and the output always has `qualified=false`.

## Important trust boundary

This tool validates both input and generated-report schemas plus internal consistency only. It does **not** authenticate:
- the source of the submitted counters;
- the actual independence or construction of a holdout;
- the observer, verifier or replay worker;
- the correctness of task expected outcomes;
- the authenticity of a claimed qualification.

In particular, a field saying that a holdout is independent is not proof. The report always states `UNVERIFIED_BY_THIS_EVALUATOR_EXTERNAL_AUDIT_REQUIRED` for holdout independence. All four holdout classes are required by the reference gate, but their factual independence remains an external-audit requirement. A contract-ready result is permission to begin external review, not a qualification decision.

## Run

From the repository root:

```sh
cargo fmt --manifest-path tools/eqc-meta-reference/Cargo.toml -- --check
cargo test --locked --manifest-path tools/eqc-meta-reference/Cargo.toml
cargo run --locked --manifest-path tools/eqc-meta-reference/Cargo.toml -- \
  --input docs/research/eqc-meta-evaluation-v0.1.json \
  --schema docs/research/eqc-meta-evaluation-v0.1.schema.json \
  --report-schema docs/research/eqc-meta-evaluation-report-v0.1.schema.json \
  --out /tmp/eqc-meta-evaluation-report.json
```

Exit codes:
- `0`: contract valid for external review;
- `1`: malformed input, schema failure or execution error;
- `2`: well-formed input that fails one or more readiness gates.

The committed fixture is synthetic and contains illustrative counters and digest strings. It is not an execution receipt, independent audit, live system test or benchmark result.
