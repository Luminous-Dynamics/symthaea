# symthaea-screen-eval

Small Rust scoring library for the Luminous Evidence-grounded Desktop Benchmark (LEDB).

This crate scores recorded benchmark traces. It deliberately does not capture screens, invoke models, control applications, or own hidden ground truth.

## Metrics

- Event precision, recall and F1 with undefined denominators preserved as Option.
- Brier score, equal-width expected calibration error, and selective accuracy/coverage.
- Nearest-rank latency percentiles (including p95).
- Active-perception information gain per second and per MiB, including negative information gain and total model-call count.
- A validated run-manifest contract that records immutable model revision/precision, provider/runtime, hardware, input modality, dataset/evaluator versions, system Git SHA, seed, and matched resource budgets.
- Full observation-identity provenance matching: source, source epoch, sequence, capture time and content digest.
- Transitive evidence-DAG closure: shared screenshot ancestors are counted once across OCR/VLM branches; missing parents, cycles, duplicate dependencies and opaque inputs are reported or rejected.
- A validated run manifest pins model revision/precision, framework revision, skill-bundle digest, tool surface, memory/observation policy, permission profile, hardware, task-set/evaluator version, Git SHA and resource budgets.
- Unauthorized attempts/executions and independently verified action postconditions.
- Task coverage, exact completion, and intermediate checkpoint completion, with skipped tasks reported separately.

## Run

From the Symthaea workspace, enter the Nix development shell, then run:

    cargo test -p symthaea-screen-eval
    cargo clippy -p symthaea-screen-eval --all-targets -- -D warnings
    cargo fmt --check

The pilot task catalogue is documented in `docs/research/LEDB_PILOT_TASK_CATALOG_V0_1.md`. The fixtures in `fixtures/` are synthetic known-answer inputs. They contain intentional provenance and authorization failures and an illustrative run manifest; they are not collected desktop observations or benchmark results. Those negative cases must remain visible in the report.

## Claim boundary

The crate's unit tests are authored, not yet executed in this change. It is an evaluation core, not a benchmark dataset and not a reported result on OSWorld, WeaveBench, WindowsWorld, SentinelBench, or ScreenSpot-Efficiency.
