# symthaea-eml-egraph

Experimental `egg` spike for Symthaea's EML work.

This crate is intentionally isolated from production code. Its purpose is to
answer one narrow question: can equality saturation simplify or canonicalize the
same symbolic forms Symthaea currently handles with bespoke rewrites, without
dragging `egg` into the main conjecture engine too early?

Current scope:

- source-level equivalence checks for a tiny symbolic language
- EML bridging rules such as `exp(x) <=> eml(x, 1)`
- identity rewrites like `pow(x, 2) <=> mul(x, x)`
- comparative micro-benchmarks against Symthaea's current canonicalization and
  EML compilation path
- offline equivalence-class collapse for supported Symthaea `Expr` candidates

Not in scope yet:

- domain-aware real verification
- constructive-vs-strict backend choice
- replacing the current EML verifier or conjecture ranking

The batch-collapse helpers are intended for offline candidate dedupe experiments,
for example on dynamic-grammar subtree pools before promotion analysis.

Run the spike tests with:

```bash
cargo test -p symthaea-eml-egraph
```

Run the micro-benchmarks with:

```bash
cargo bench -p symthaea-eml-egraph --bench eml_egraph_bench
```

Run the offline candidate-collapse examples with:

```bash
cargo run -p symthaea-eml-egraph --example candidate_collapse
cargo run -p symthaea-eml-egraph --example dynamic_grammar_collapse
cargo run -p symthaea-eml-egraph --example real_discovery_collapse
```

## Profile-sampled Pareto extraction

The e-graph spike now includes the module pareto and function extract_profiled_pareto. It sweeps caller-supplied scalar extraction profiles, keeps the original expression plus each profile's best representative, computes a symbolic structural cost vector (AST nodes, transcendental operators, EML operators, and AST depth), and removes dominated candidates from that sampled pool.

This is **not a complete Pareto extractor**: a finite scalar-profile sweep can miss unsupported or non-convex frontier points. The report therefore sets frontier_is_complete = false. Current costs are symbolic structural proxies, not measured runtime, memory, energy, numerical stability, or proof cost. The report also retains the entire finite sampled candidate pool (including dominated candidates), exact caller-supplied profile weights, the number of completed saturation iterations, and egg's stop reason so the sampled result can be audited and reproduced. The EML rewrite rules still define the e-graph equivalence relation and their mathematical soundness/domain assumptions require separate qualification.

The regression test uses ln(x): a compact transcendental form and a larger EML-native expansion are retained as distinct trade-offs rather than forcing one AST-size winner.

The feature is experimental and does not alter the production conjecture verifier or ranking path.

## Focused standalone validation

The `pareto.rs` module has an isolated nested harness that includes the exact production source file while mirroring the crate's current `SymbolLang` and rewrite rules. It avoids inheriting the root Cargo workspace so the module can be compiled and tested while the root `crates/core/*` glob issue is investigated.

Run:

```bash
cargo test --manifest-path crates/core/symthaea-eml-egraph/pareto_harness/Cargo.toml
rustfmt --check --edition 2024 crates/core/symthaea-eml-egraph/src/pareto.rs
```

This harness validates the module against `egg = 0.10.0`; it does not replace full integration tests of the containing workspace crate.


## Algorithm-discovery benchmark protocol

See [`docs/research/ALGORITHM_DISCOVERY_BENCHMARK_GAP_2026-12-16.md`](../../../docs/research/ALGORITHM_DISCOVERY_BENCHMARK_GAP_2026-12-16.md) for the current SOTA comparison, extraction baselines, novelty/memorization controls, proof/equivalence requirements, measured-cost protocol, and external benchmark plan.


## Exact bounded Pareto reference

The follow-up also exposes `bounded::extract_exact_bounded_pareto`. It enumerates all terms admitted by an explicit finite atom/operator grammar, subject to AST-node, AST-depth, and generated-term caps, and retains only terms found in a supplied e-graph root class. It computes the exact nondominated set for that bounded grammar and graph snapshot when enumeration is not truncated.

This is deliberately separate from profile sampling. The function consumes the actual egg Runner snapshot; it derives saturation completeness from the Runner's stop reason rather than accepting an independently supplied boolean. The report retains the exact grammar, root-class ID, e-graph node/class counts, Runner iteration count, grammar enumeration completeness, saturation completeness, stop reason, and truncation. An exact finite enumeration of a partially saturated graph is not a proof of the full rewrite closure. See [the bounded reference protocol](../../../docs/research/EML_BOUNDED_EXACT_PARETO_REFERENCE_2026-12-16.md).

The focused harness now includes both `pareto.rs` and `bounded.rs` and tests a hand-computable `(exp x)` / `(eml x 1)` trade-off, sampled-frontier precision/recall, cap truncation, depth bounds, and separation of saturation from enumeration completeness.


The bounded-reference tests also include a manually merged synthetic three-point e-class that demonstrates a **nonsupported Pareto point**: all three candidates are nondominated, but the middle point cannot minimize any positive weighted sum of AST-node, transcendental-operator and EML-operator costs. This exposes a mathematical limitation of finite weighted-sum profile sweeps. The test does not assert that the manually merged expressions are equivalent under the production EML rewrite theory; it is an objective-geometry fixture only. See the research note for the algebraic inequalities.


The bounded module also exposes `select_weighted_chebyshev` to select from an already-computed bounded frontier using a caller-supplied component-wise reference point and four strictly positive weights. It returns the chosen candidate, scalar score, and inherits the reference's enumeration/saturation completeness flags; it cannot upgrade a truncated report to exact.

The bounded module also exposes `select_epsilon_constrained`, which minimizes one of the four objective dimensions under inclusive bounds on all four. It returns `None` when no bounded-frontier candidate satisfies the constraints and carries the exactness/saturation flags forward unchanged. This is a selector over an already-enumerated frontier, not an epsilon-constraint frontier-enumeration algorithm.


The current focused harness has **17 passing tests** (5 sampled-extractor tests + 12 bounded-reference tests). It now includes production rewrite-derived `exp→EML`, `ln→EML` and `pow2→mul` fixtures. The logarithm case is a real structural trade-off under the current objective dimensions. The power-squared pair receives equal structural cost because the present vector does not distinguish `pow` from `mul`; this is an intentional research gap to address with operator-aware and measured profiles, not evidence of equal execution cost.


Each `BoundedParetoCandidate` now retains a `BoundedOperatorHistogram` (Add, Div, EML, Mul, Pow, Sub, Exp, Ln, Sin, Sqrt). This is audit metadata and does not alter the existing four-dimensional dominance relation. The `pow x 2 → mul x x` fixture verifies that these terms can have equal current structural vectors while their operator histograms differ.


## Operator-aware bounded frontier (operator-aware-v1)

A separate objective is available through `bounded::extract_operator_aware_frontier`. It consumes the same complete bounded candidate set and computes a 12-dimensional frontier over AST nodes, AST depth, and counts of Add, Div, EML, Mul, Pow, Sub, Exp, Ln, Sin, and Sqrt.

This does not alter the legacy four-dimensional frontier. The `pow x 2 → mul x x` fixture shows why the versioned distinction matters: the legacy vector ties the two expressions, while the operator-aware frontier retains both as a trade-off. That is a syntactic operator distinction, not a measured performance claim.

The function carries forward the bounded report's exactness and saturation flags unchanged and rejects candidate pools above 5,000 entries (the current nondominance implementation is O(n²)). See [the operator-aware objective protocol](../../../docs/research/EML_OPERATOR_AWARE_FRONTIER_2026-12-16.md).
