# ActiveSciBench compatibility and query contract

**Status:** public-fixture subset only; no oracle calls, campaign execution or scientific results are claimed.  
**Parent:** [#14401](https://github.com/Luminous-Dynamics/symthaea/issues/14401).  
**Composes:** #11171 AgentView/AgentAction, #11015 action/evidence traces, #12471 MethodSpec, #14022 METHODE conformance, #13818 authenticated replay, #9332 sealed task/oracle custody, #10756 evaluator integrity.

## Pinned upstream snapshot

- Repository: [scientific-discovery/LLM-AutoSciLab](https://github.com/scientific-discovery/LLM-AutoSciLab)
- Commit: `467fa184ba537d26b2228ee3f3a8c052d9bfca58`
- Root license at this commit: MIT; third-party dependencies/data retain their own license obligations.
- Public Chem noise manifest: 27 entries.
- Public curated GRN examples: 5 entries.
- Public GRN prompt-noise manifest: 18 entries.

The paper/project page describes a larger benchmark (57 Chem and 45 GRN tasks, plus NewtonBench). The three public manifests pinned here do **not** establish a complete reproduction of those 57/45 task sets. This adapter labels the local coverage `PUBLIC_FIXTURE_SUBSET_ONLY`; it must never promote a paper-level reproduction claim without the full task package, evaluator, data rights and exact official splits.

### Verified runner-to-manifest mapping at the pinned commit

The pinned upstream runner source confirms which public task files the released scripts actually default to:
- `scripts/run_chembench_llm_autoscilab_budget.py` defaults to `configs/noise_studies/chembench_llm_autoscilab_noise27.json` (27 entries).
- `scripts/run_grn_prompt_budget.py` defaults to `configs/noise_studies/grnbench_prompt_noise18.json` (18 entries), then delegates to the GRN graph runner.
- `scripts/run_llm_autoscilab_grn_graph_examples.py` defaults to `configs/grnbench_llm_autoscilab_examples.json` (five curated entries) when run directly.
- `scripts/run_all_benchmarks.py` dispatches the family-specific runners and allows explicit manifest overrides.

The README's “paper release” launcher therefore does not itself prove that the 57/45 task counts are present locally. The actual task input is the selected manifest path, and each run must record the exact manifest blob, entry IDs and count. These runner files and the launcher are now pinned in the adapter manifest alongside the fixture manifests and oracle source files.

### Dependency and license provenance

The upstream `THIRD_PARTY_LICENSES.md` is now pinned by Git blob SHA-1. It identifies NewtonBench (MIT), PySR and NOTEARS (Apache-2.0), GENIE3 and pcalg (GPL-2.0-or-later), and Qwen2.5-7B-Instruct (Apache-2.0); hosted model services have separate terms. This inventory is a provenance record, not a legal clearance for each dataset, benchmark artifact, package or model use. Dataset-level rights and third-party terms remain **NOT ADMITTED** until independently reviewed.

The pinned `requirements.txt` uses lower-bounded versions (for example `numpy>=1.26`, `scipy>=1.11`, `pysr>=0.18`) rather than a complete dependency lock. A reproduction environment must therefore resolve and record exact package versions, transitive dependencies, OS/container image, compiler and model/API configuration separately. The Rust adapter does not import these Python packages and does not vendor the upstream Python implementation.

All three fixture JSON files are pinned byte-for-byte using Git blob SHA-1, including Git's `blob <length>\\0` framing. The compatibility manifest separately pins the upstream commit, README, root LICENSE, both oracle source files and all three public manifests. Task-level dataset rights and the upstream third-party license inventory still require audit before any dataset/vendor reuse.

## Paradigm: distinguish mechanisms, not just fit curves

A query must bind to an existing AgentView offer. It cannot mint permissions or broaden the query catalog. It carries:
- exact task/domain/query type and stage;
- permitted action-offer identity and payload digest;
- evidence-prefix digest and decision time;
- exact offered parameter names and values;
- estimated experiment cost against the offered budget;
- at least two scoped competing mechanisms for mechanism-disambiguation;
- normalized, per-hypothesis outcome forecasts; and
- explicit acquisition semantics.

True posterior-backed EIG requires prior, observation model/likelihood, posterior update, outcome partition and cost-model digests. EVSI additionally requires a utility/loss digest. Robust/minimax requires an outcome partition, loss/utility and cost. Hypothesis disagreement and heuristic proxies remain separate labels; they are not silently renamed EIG.

The initial contract separates two regimes:
1. **Mechanism disambiguation:** choose an intervention whose predicted outcomes separate competing hypotheses.
2. **Parameter refinement:** refine parameters only after a mechanism hypothesis is explicitly retained.

### Forecast and robust-decision invariants

All competing forecasts for one query must use the **same outcome-label partition**. A missing category must be represented explicitly with probability zero; silently changing the event space makes cross-hypothesis comparison invalid. For `HypothesisDisagreement`, the adapter computes the maximum pairwise total-variation distance from the normalized integer-micro distributions. Identical forecasts produce zero disagreement and are rejected as non-discriminating. This statistic is not expected information gain, does not incorporate utility or experiment cost, and does not prove that the selected query is optimal.

A `RobustMinimax` query must bind an explicit ambiguity-set digest, risk-measure digest, utility/loss, outcome partition and cost model, as well as a candidate-reported worst-case risk estimate and a preregistered maximum acceptable risk. The offline contract checks presence and the numeric bound only. It does **not** recompute the uncertainty set, worst-case expectation, EIG, EVSI, calibration or utility. Those values remain untrusted until #10756/#13567 or another independently authorized evaluator recomputes the referenced evidence under #13818 replay.

Permitted offers are themselves checked for non-empty identity, SHA-256 integrity reference, positive budget, non-empty typed parameter constraints and a domain-compatible query kind (Chem/enzyme assay or GRN/intervention). Observed measurement keys must be non-empty and values finite. These checks reject malformed contracts; they do not authenticate the AgentView offer or oracle.

Predictive fit is not mechanism recovery. Evaluator-owned identifiability, symbolic law/graph recovery and predictive-fit dispositions are separate fields. Non-identifiable mechanisms must remain non-identifiable; the candidate cannot set evaluator truth.

## Candidate/evaluator separation

The candidate sees only the permitted offer, available evidence prefix, hypotheses/forecasts and allowed numeric measurement outputs. Hidden laws, true signed graphs, nuisance variables, hidden labels and evaluator-only data remain sealed. Observation receipts must bind the exact query payload and can contain only finite numeric measurements; failed/not-run attempts cannot carry scientific measurements.

The receipt/query types are references and integrity bindings, not authentication. The upstream oracle must be separately controlled and the result receipt authenticated/replayed by #13818 before it counts as independent evidence.

## Build and validate

```sh
cargo fmt --manifest-path tools/sym-rsi-activesci-adapter-reference/Cargo.toml -- --check
cargo test --manifest-path tools/sym-rsi-activesci-adapter-reference/Cargo.toml --locked
cargo clippy --manifest-path tools/sym-rsi-activesci-adapter-reference/Cargo.toml --locked --all-targets -- -D warnings
cargo run --manifest-path tools/sym-rsi-activesci-adapter-reference/Cargo.toml --locked
```

This crate is standalone and offline. It has no Python runtime dependency, no HTTP client, no live oracle runner and no benchmark submission adapter. The initial validation is only exact public-manifest compatibility and typed query/observation contract conformance. No ActiveSciBench task has been executed or scored by Symthaea.
