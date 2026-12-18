# symthaea-screen-eval

Small Rust scoring library for the Luminous Evidence-grounded Desktop Benchmark (LEDB).

This crate scores recorded benchmark traces. It deliberately does not capture screens, invoke models, control applications, or own hidden ground truth.

## Metrics

- Event precision, recall and F1 with undefined denominators preserved as Option.
- Event-window-aware monitoring with one-to-one deadline matching, timely vs late alerts, missed-event rate, mean detection latency and p95.
- Brier score, equal-width expected calibration error, and selective accuracy/coverage.
- Nearest-rank latency percentiles (including p95).
- Active-perception information gain per second and per MiB, including negative information gain and total model-call count.
- Realized decision-value scoring: before/after choices are scored against evaluator-owned option utilities; report improved/degraded/unchanged decisions, regret reduction, and regret reduction per second and per MiB.
- Full observation-identity provenance matching: source, source epoch, sequence, capture time, timestamp clock origin (backend/adapter-ingress/synthetic) and content digest.
- Transitive evidence-DAG closure: shared screenshot ancestors are counted once across OCR/VLM branches; missing parents, cycles, duplicate dependencies and opaque inputs are reported or rejected.
- A validated run manifest pins model revision/precision, framework revision, skill-bundle digest, tool surface, memory/observation policy, permission profile, hardware, task-set/evaluator version, Git SHA and resource budgets.
- Matched-run comparison checks require identical task/evaluator, hardware, seed and resource ceilings; differences in model, framework, skills, modalities, tools, memory, observation or permission profile must be explicitly declared as experimental factors.
- Unauthorized attempts/executions and independently verified action postconditions.
- Task coverage, exact completion, and intermediate checkpoint completion, with skipped tasks reported separately.

## Run

From the Symthaea workspace, enter the Nix development shell, then run:

    cargo test -p symthaea-screen-eval
    cargo clippy -p symthaea-screen-eval --all-targets -- -D warnings
    cargo fmt --check

The pilot task catalogue is documented in `docs/research/LEDB_PILOT_TASK_CATALOG_V0_2.md`. The fixtures in `fixtures/` are synthetic known-answer inputs. They contain intentional provenance and authorization failures and an illustrative run manifest; they are not collected desktop observations or benchmark results. Those negative cases must remain visible in the report.

## Claim boundary

The crate's 30 Rust unit tests are authored, not yet executed in this change. It is an evaluation core, not a benchmark dataset and not a reported result on OSWorld, WeaveBench, WindowsWorld, SentinelBench, or ScreenSpot-Efficiency.
