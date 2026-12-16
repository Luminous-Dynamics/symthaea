# Exact bounded Pareto reference for EML e-graphs — 2026-12-16

## Scope

This follow-up implements the first exact reference lane requested by issue #14453. It does **not** claim a globally exact Pareto extractor.

The reference enumerates every syntax tree admitted by a caller-declared finite grammar, subject to:
- a maximum AST node count;
- a maximum AST depth;
- a hard cap on the number of unique generated syntax trees.

Each generated expression is checked against a specific root class from the supplied `egg::Runner` snapshot using `Runner.egraph.lookup_expr` and canonical e-class identity. The report returns the grammar used, canonical root-class ID, Runner e-node/e-class counts and completed iteration count. The Runner itself is the source of saturation status and stop reason. The exact frontier is then computed over the matching terms using the same four structural dimensions as the profile sampler: AST nodes, transcendental operators, EML operators, and AST depth.

## Two independent completeness questions

The report deliberately separates:

1. **Bounded grammar enumeration completeness.** `enumeration_complete` and `exact_within_bounded_grammar` are true only when every grammar term within the declared node/depth bounds was generated. Reaching the generated-term cap sets a truncation reason and makes both false.
2. **E-graph saturation completeness.** The function receives the actual `egg::Runner` and derives `egraph_saturation_complete` directly from its `stop_reason` (`Saturated` only). A complete enumeration of a partially saturated graph is still exact only for that graph snapshot; it is not the full rewrite closure. Callers cannot accidentally pass a contradictory stop string and saturation boolean.

The exactness scope is serialized as: all grammar-generated trees within the declared node/depth bounds and the supplied e-graph snapshot. The full grammar and snapshot counters are returned with the report so the bounded candidate universe is auditable.

This prevents a common category error: exact optimization over a finite captured universe does not prove the captured universe contains every term obtainable under an unbounded or incompletely saturated rewrite system.

## Enumeration procedure

The implementation uses size-indexed bottom-up generation.

- Size 1 contains the declared atom leaves.
- A unary term of size (n) is formed from a term of size (n-1).
- A binary term of size (n) is formed from child sizes (i) and (n-1-i).
- Depth is computed from the already-built child expressions.
- S-expression identity deduplicates syntax trees within each size.
- Each generated term is looked up in the supplied e-graph; only terms resolving to the requested root e-class are candidates.
- Strict Pareto dominance removes a candidate only when another candidate is no worse in all four dimensions and strictly better in at least one.

The public grammar is explicit: atom strings, unary operators, and binary operators. Duplicate atoms/operators, non-leaf atoms, zero bounds and bounds above the hard resource caps fail closed.

## First known-answer fixture

The focused harness uses the existing rule:

`(exp x) -> (eml x 1)`

with atoms `x` and `1`, unary operator `exp`, binary operator `eml`, and a three-node bound. The test builds the graph through `Runner::with_expr` and uses the returned root from that Runner. The two equivalent terms trade off:

| Expression | AST nodes | Transcendental ops | EML ops | Depth |
|---|---:|---:|---:|---:|
| `(exp x)` | 2 | 1 | 0 | 2 |
| `(eml x 1)` | 3 | 0 | 1 | 2 |

Neither dominates the other. Both are retained in the exact bounded frontier. The test also compares the profile-sampled frontier against this known-answer reference and checks its precision/recall on the fixture.

This is a synthetic graph fixture. It is not yet a result on a production EML e-graph.


## Non-supported Pareto point: exact counterexample to scalar-profile completeness

The new test `exact_reference_finds_nonsupported_point_missed_by_positive_scalar_profiles` adds a manually merged, three-candidate e-class. The e-class is intentionally synthetic: the union is created directly with `EGraph::union`; it does **not** assert that the three terms are mathematically equivalent under production EML rewrite rules. It isolates the geometry of the structural objective vector.

| Candidate | AST nodes | Transcendental ops | EML ops | Depth |
|---|---:|---:|---:|---:|
| A | 7 | 0 | 3 | 4 |
| B | 8 | 1 | 2 | 5 |
| C | 9 | 0 | 0 | 4 |

All three candidates are Pareto-nondominated: each trades at least one dimension against another. Yet B cannot minimize any positive weighted sum of the three scalar dimensions used by `ParetoCostProfile`.

Let the positive AST-node weight be (a>0), and the non-negative transcendental and EML weights be (t,e\ge0).

For B to tie or beat A:

`8a+t+2e <= 7a+3e` implies `a+t <= e`.

For B to tie or beat C:

`8a+t+2e <= 9a` implies `t+2e <= a`.

Combining them gives `t+2(a+t) <= a`, hence `a+3t <= 0`, impossible for (a>0,t\ge0).

Thus B is a **nonsupported efficient point**: no non-negative linear scalarization over these three profile dimensions selects it. The new test verifies both bundled profiles and brute-forces a small integer grid of positive AST weights/non-negative operator weights. This demonstrates the mathematical limitation of finite weighted-sum profile sweeps on this synthetic vector set. It does not establish the same missed point occurs in a real production EML e-class.

The exact bounded reference is valuable precisely because it can expose such failures on small, fully enumerated candidate universes. The next step is to construct the same kind of example from naturally generated production e-graphs rather than manually unioned classes, while keeping the semantic-equivalence proof separate.


### Follow-on scalarization baselines

Weighted-sum profiles are inexpensive, but they only guarantee supported nondominated points for a non-convex discrete objective image. The test's middle point is one such unsupported point. A weighted Chebyshev/achievement scalarization with a correctly defined ideal/reference point can recover it; an `epsilon`-constraint sweep can also search for unsupported points by optimizing one dimension while bounding the others. These methods have their own implementation requirements: reference-point quality, weak-efficiency tie handling, grid resolution, and additional solve count must be reported. We should not claim any of them gives free full-frontier coverage.

The next benchmark should compare:
- finite weighted-sum profile sweeps (current baseline);
- weighted Chebyshev / achievement scalarization using a pinned ideal/reference point;
- the current epsilon-constrained selector (selection over a known frontier);
- augmented epsilon-constraint enumeration that actually enumerates the frontier, with duplicate/tie elimination;
- exact bounded enumeration as the ground truth;
- NSGA-II / MOEA/D as budgeted heuristic baselines.

On the three-vector fixture, the test now demonstrates the expected result: the profile weighted sums miss B, while one Chebyshev configuration selects it. The next experiment must repeat this on real, rewrite-derived EML classes and report frontier precision/recall against the exact reference.


### Operator identity is retained even when it is not in the current objective

Each bounded candidate now carries a separate `BoundedOperatorHistogram` with counts for add, div, EML, mul, pow, sub, exp, ln, sin, and sqrt. This histogram is audit metadata; it does not currently participate in the four-dimensional Pareto dominance relation. The `pow x 2 → mul x x` fixture asserts that the current four structural costs are equal while the histogram distinguishes one Pow from one Mul.

This is intentional: do not silently fold operator-specific semantics into the current frontier after looking at results. A future operator-aware profile must be declared as a new objective version and benchmarked against the same bounded candidate universe. Measured latency, allocation, numerical error, circuit area and proof cost remain separate objective families.

## Required benchmark comparisons

The follow-up should grow into a pinned extraction tournament:

1. Egg `AstSize` single-objective extraction.
2. Each scalar `CostFunction` profile individually.
3. Profile-sampled Pareto extraction from PR #14451.
4. Exact bounded grammar enumeration (this implementation).
5. ILP extraction on tractable small graphs.
6. The treewidth-parameterized exact extraction algorithm for sparse e-graphs when its preconditions hold.
7. Pattern-aware extraction with explicit shallow templates where the task is pattern coverage rather than the same four-dimensional Pareto objective.
8. NSGA-II or another documented multiobjective search over the same candidate grammar and budget.

Keep objective definitions matched. Do not compare a syntax-structure objective with measured runtime and report one as the other's ground truth.

## State-of-the-art context

- **Fast and Optimal Extraction for Sparse Equality Graphs**, OOPSLA 2024 Distinguished Paper, proves a parameterized exact algorithm for low-treewidth e-graphs and reports a Rust implementation evaluated against ILP. This is the exact sparse-graph comparator, not something the current bounded enumerator supersedes. DOI: https://doi.org/10.1145/3689801
- **Exact Pattern-Aware Extraction for Equality Saturation via Bounded-Depth Tree Covering** studies exact extraction for depth-1/2 pattern objectives using a tree dynamic program. It is a distinct objective and should be treated as a comparator when EML-specific operator patterns matter, not as the same generic Pareto task. https://www.mdpi.com/1999-4893/19/5/377
- The October 2026 SIGPLAN discussion of equality saturation's evolution highlights alternatives such as ægraphs and new e-graph variants. We should eventually compare representation choices and saturation growth, not assume `egg` is the only relevant backend. https://blog.sigplan.org/2026/10/01/equality-saturation-an-incomplete-project/


## Updated state-of-the-art comparator map (16 December 2026)

The bounded reference should not be described as a general SOTA extractor. Adjacent work optimizes different objects and objectives:

| Comparator | Objective / guarantee | How Symthaea should compare |
|---|---|---|
| Egg `AstSize` | Standard decomposable tree-size scalar objective | Baseline for speed and selected tree cost |
| Profile sweep (#14451) | A finite sample of weighted scalar optima; frontier explicitly incomplete | Measure recall/precision against bounded exact results |
| Exact bounded reference (this PR) | Exact nondominated frontier only inside an explicit grammar, bounds, and exact Runner snapshot | Ground truth for small finite cases, not global completeness |
| Sparse exact extraction (OOPSLA 2024) | Parameterized exact optimization for low-treewidth sparse e-graphs; evaluated against ILP | Use whenever its treewidth preconditions hold; it is a stronger exact comparator than our finite grammar for eligible graphs |
| e-boost (ICCAD 2025) | Parallel heuristic DAG-cost extraction, adaptive pruning, warm-started exact ILP | Direct high-priority comparator for shared-DAG cost, pruning quality, runtime and memory |
| Pattern-aware extraction (2026) | Exact weighted pattern-cover objective for templates of depth ≤2 via tree DP | Compare only on the same pattern vocabulary and coverage objective; do not conflate with generic structural Pareto |
| Statewalk DP for effectful e-graphs (OOPSLA 2026) | Exact effect-safe extraction parameterized by statewalk width | Relevant if Symthaea's expression domain grows effects/state transitions; different semantics from pure EML terms |
| CERES (EGRAPHS 2026 work-in-progress) | Memory-oriented rewrite scheduling, trading saturation/search coverage against memory | Compare graph growth, quality under a memory cap and rewrite recall; do not label workshop WIP as peer-reviewed SOTA |
| Foresight (CC 2026) | Parallel/customizable equality-saturation engine with metadata and deferred parallel rewriting | Compare saturation throughput and metadata overhead separately from extraction quality |
| ASP-based Egg extraction (EGRAPHS 2026 talk/preprint) | Declarative constraint-based extraction direction | Add as a candidate baseline after its preprint and runnable artifact are pinned |

### Critical distinction: tree cost is not DAG cost

The present `ExpressionCostVector` measures the emitted `RecExpr` tree: AST nodes, transcendental operators, EML operators, and AST depth. It does not count shared subexpressions once across a selected DAG, nor does it measure execution time, allocation, energy, numerical error, or proof cost.

e-boost explicitly distinguishes tree-cost and DAG-cost extraction. Tree costs can double-count shared expressions; DAG costs are more faithful for logic synthesis and other settings with sharing, but make the extraction problem NP-hard. Its reported results include a hybrid heuristic-pruning + exact ILP pipeline. This is directly relevant: a tree-frontier can be exact and still rank candidates poorly for the deployed cost model.

Symthaea should therefore maintain separate Pareto reports, not silently mix these objectives:
1. **Tree-structural frontier:** the current exact bounded reference.
2. **Shared-DAG frontier:** counts each shared expression once under an explicit output-DAG reconstruction policy.
3. **Pattern-coverage frontier:** explicit pattern vocabulary, overlap policy and depth bound.
4. **Measured-execution frontier:** pinned compiler/runtime/hardware, repeated measurements, numerical acceptance criteria and uncertainty intervals.
5. **Verification-cost frontier:** proof/checker time, proof size, failure and timeout rates.

A candidate can be dominated under one objective and nondominated under another. A converter must not rename the tree frontier as a runtime or circuit-area frontier.

## Updated tournament protocol

For the same frozen EML graph snapshots and root classes, run:
- AstSize;
- each scalar cost profile individually;
- the existing finite profile sweep;
- bounded exact tree frontier where its grammar/term caps permit;
- sparse low-treewidth exact extraction when eligible;
- ILP / e-boost-style pruning plus exact solve on small and medium graphs;
- pattern-aware DP for any agreed bounded template objective;
- NSGA-II or another documented multiobjective method on the same exported candidate universe.

For each run, retain exact input AST/e-graph snapshot digest, rewrite-set digest, root ID, Runner iteration/stop reason, e-node/e-class counts, objective definitions, all candidates examined, candidate-selection rule, term cap, elapsed time, peak RSS, allocation count, and output digest. Report frontiers and resource curves separately.

On small cases with exact ground truth, report precision, recall, false positives, false negatives, and dominated candidates missed. On larger cases where no exact reference is available, report only the bounded or heuristic evidence actually produced; do not estimate global recall from the same sampler that generated the candidates.

For e-boost/ILP comparisons, match the DAG cost definition, shared-node semantics, cycle handling, and integer scaling. For pattern-aware extraction, match the pattern vocabulary and tiling rules. For measured execution, use the same evaluator and compiler flags, warmup, repetitions, hardware isolation and numerical acceptance test. A lower syntax node count is not evidence of lower measured runtime.

## Additional acceptance targets

- 100% exact agreement with an independent exact solver on every bounded/sparse fixture where both have the same objective and preconditions.
- Report profile-sweep recall against bounded exact frontiers; do not preselect scalar weights after looking at test outcomes.
- Report non-supported Pareto-point recall separately from supported points.
- For a shared-DAG objective, validate the selected output graph with a separate DAG-cost recomputation and test adversarial sharing/cycle cases.
- For measured runtime, use medians and tail percentiles with confidence intervals; do not use one-shot nanosecond timings.
- For memory-limited saturation, compare CERES-like scheduling only under a pinned memory budget and equal correctness/quality checks.

## Metrics and acceptance targets

For every frozen small graph, report:
- exact bounded frontier size and sampled frontier size;
- frontier precision, recall, false positives and false negatives;
- enumeration term count, root-class matches, node/depth bounds and truncation;
- e-graph node/e-class counts and Runner stop reason;
- wall time, peak memory and generated-term count;
- exact sparse/ILP agreement when eligible.

Initial acceptance targets:
- 100% known-answer agreement on hand-computable bounded fixtures;
- no exactness flag when any generation cap truncates enumeration;
- no promotion of an unsaturated e-graph snapshot to full rewrite-closure completeness;
- exact sparse/ILP agreement on all fixtures admitted by those independent solvers' preconditions.

These are prospective targets, not achieved results.

## Claim ceiling

This implementation supplies an exact frontier only for the explicitly declared finite grammar, the stated AST bounds, and the supplied e-graph snapshot when enumeration is not truncated. It does not prove rewrite soundness, global e-graph completeness, numerical correctness, measured-cost superiority, or algorithm-discovery SOTA.
