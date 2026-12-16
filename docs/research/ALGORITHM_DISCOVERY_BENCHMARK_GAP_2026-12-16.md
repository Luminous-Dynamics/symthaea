# Algorithm-discovery benchmark gap and evaluation protocol — 2026-12-16

## 1. Current field baseline

Symthaea should not position itself as the first system to generate algorithms, evolve complete programs, use contracts, adapt algorithms online, or preserve cross-run experience.

| System / line of work | Established capability | Required Symthaea comparison |
|---|---|---|
| A2DEPT (ICML 2026) | System-level algorithm synthesis through evolutionary program trees and feedback-driven code repair; reports a 9.8% average optimality-gap reduction against its evaluated baselines. | Whole-program evolutionary synthesis at matched search/evaluation budget. |
| LACE (Nature Machine Intelligence, 1 Oct 2026) | Verified input/output/problem contracts, tool library, and time-constrained complementary evolution of specialist heuristic portfolios. Reports 0.945 average on 36 classical CO-Bench problems vs 0.870 for its strongest compared LLM system; on four structurally new problems it reports 0.97–0.99 while five LLM baselines produced no feasible algorithm. | Strongest direct CO algorithm-discovery baseline. Match its 40-task split, portfolio design, run budget, and checker. |
| OnDesign (preprint, 21 Sep 2026) | Online, state-conditioned algorithm redesign: the algorithm itself becomes a decision variable and is repeatedly regenerated using optimization-state observations and prior design history. | Online adaptive design baseline; compare state reports, proposed edits, validation, and end-to-end run cost. |
| SEDIMA / AlgoEvo | Persistent insight/experience memory and cross-task transfer for evolutionary search. | Memory/retrieval baselines and ablations; demonstrate gains beyond storing and reusing prior heuristics. |
| Exact sparse-e-graph extraction (OOPSLA 2024) | Proven optimal extraction on sparse equality graphs under low-treewidth conditions, with a Rust implementation compared with ILP. | Exact reference on tractable e-graphs; do not claim exactness from finite scalar-profile sampling. |

The literature review available online on 11 November 2026 included 33 primary studies and reported that four included mathematical verification, two evaluated on physical hardware, and one explicitly tested novelty rather than recombination. This points to an important evidence gap, but it is not proof that any one system is superior. See the review DOI: https://doi.org/10.1016/j.asoc.2026.116823.

## 2. What the current EML PR actually contributes

The profile-sampled Pareto extractor:

- runs the existing EML rewrite set in an egg e-graph;
- obtains one scalar-optimal representative per caller-supplied cost profile;
- includes the original input expression;
- measures each sampled term using AST nodes, transcendental operator count, EML operator count, and AST depth;
- preserves the full finite sampled candidate pool, including dominated terms;
- removes strictly dominated terms from the displayed sampled frontier;
- records the number of saturation iterations and Runner stop reason;
- always reports `frontier_is_complete = false`.

This is a narrow candidate-diversity and auditability feature. Scalar profile sweeps can miss non-convex or unsupported Pareto points. The structural vector is not measured runtime, memory, energy, numerical stability or proof cost. The e-graph's equivalence relation still relies on the existing rewrite rules, whose domains and mathematical soundness require separate qualification.

## 3. Required EML extraction baselines

Use fixed, version-pinned expression/e-graph fixtures and independent expected equivalence classes.

1. **AstSize**: current production baseline.
2. **Single scalar CostFunction profiles**: each profile individually, with exact same rewrite set and saturation budget.
3. **Profile-sampled Pareto**: this PR's approach; report sampled pool and explicitly incomplete frontier.
4. **Exhaustive bounded enumeration**: enumerate all finite expression trees below a node/depth bound for small e-graphs; serves as a ground-truth frontier for that bound.
5. **Exact sparse-e-graph extraction**: compare on graphs meeting the algorithm's treewidth assumptions.
6. **ILP extraction**: exact small-instance comparator where tractable.
7. **Multiobjective search baseline**: NSGA-II or another documented MOEA over the same candidate grammar, with equal candidate/saturation budgets.

Report frontier precision/recall against bounded exhaustive ground truth, hypervolume only after objective scales are defined, number of distinct semantic equivalence classes, wall time, peak memory, saturation size, and extraction effort. A larger candidate list is not necessarily a better result.

## 4. Required algorithm-discovery baselines

For algorithm-level claims, EML extraction alone is insufficient. Compare:

- domain-specific human-designed and classical solvers;
- direct LLM prompting;
- LACE;
- A2DEPT;
- OnDesign for online/state-conditioned scenarios;
- SEDIMA/AlgoEvo-style experience and retrieval baselines;
- SMAC/irace and classical design of experiments where algorithm configuration is the task;
- exact solvers on small instances.

Keep candidate grammar, model access, evaluation calls, CPU/GPU time, inference/token spend, verification budget, stopping condition and human interventions matched or explicitly accounted for.

## 5. Novelty and memorization controls

Each claimed discovery should be compared with:

- exact canonical AST equality;
- alpha-normalized and commutative/associative normalized forms where semantics permit;
- subexpression and rewrite-derivation overlap against the known library;
- nearest retrieved program/heuristic and skill-memory entry;
- a recombination baseline that can combine the same known primitives;
- held-out task structures, not merely held-out seeds from the same generator.

Classify a result as:
1. direct retrieval;
2. parameter/configuration adaptation;
3. recombination of known mechanisms;
4. structural novelty within the declared grammar;
5. a new primitive or representation requiring independent confirmation.

A novel-looking syntax tree is not sufficient evidence of a novel algorithm.

## 6. Semantic correctness and proof obligations

Separate:
- rewrite equivalence under the declared EML theory;
- domain assumptions (real/complex, positivity, zero/singularity boundaries, numerical precision);
- implementation correctness;
- evaluator/benchmark correctness;
- optimization feasibility.

For small fixtures, compare e-graph equivalence against an independent symbolic or SMT-backed checker. For numerical domains, use property-based tests and high-precision differential checks around singularities and branch boundaries. Do not label executable property checks as mathematical proof. Record the derivation or explanation proof when supported by egg explanations; otherwise state that only the rewrite relation was used.

## 7. Measured multi-resource profiles

Before describing a Pareto frontier as a deployment frontier, collect repeated measurements under pinned conditions:

- compiler/toolchain and optimization flags;
- CPU model, core pinning, frequency governor and OS;
- warm/cold cache policy and warmup;
- input-size distribution and representative workload;
- repeated latency distribution and confidence interval;
- peak resident memory and allocation count;
- generated code size;
- numerical error/stability where applicable;
- verification/proof cost and failure rate.

Use held-out runs to evaluate cost-model prediction error. Use confidence-aware dominance: do not discard a candidate if uncertainty intervals materially overlap. Hard correctness, feasibility and safety gates are constraints, never compensatory objectives.

## 8. External optimization benchmarks

For algorithm discovery beyond expression extraction:

- **CO-Bench / LACE's 40 problems**: strongest direct LACE comparison; preserve the 36 classical / four structurally new split.
- **FrontierOR**: standardized OR tasks and unseen-instance generalization; official checkers required.
- **OEISPerf**: correctness-preserving algorithmic code optimization.
- **AlgoTune**: expert-contributed numerical and algorithmic optimization.
- **ALE-Bench**: long-horizon heuristic engineering.

Keep task versions and evaluator digests pinned. Report feasibility/correctness, objective quality, time, memory, all-in cost, transfer regret and robustness separately.

## 9. Success criteria for a stronger claim

A meaningful Symthaea result would require all of the following:

- the sampled frontier contains candidates missed by AstSize and scalar-only selection;
- bounded exhaustive or exact sparse-graph checks establish the quality of the frontier on tractable fixtures;
- the extracted candidates pass independent semantic/domain checks;
- novelty analysis distinguishes structural discoveries from retrieval/recombination;
- measured resource profiles reproduce on held-out hardware runs;
- a downstream task demonstrates better objective quality or lower all-in cost than strong baselines;
- all improvements reproduce across seeds and held-out task families.

Until then, describe the current contribution as profile-sampled Pareto extraction with auditable candidate-pool evidence—not a new exact extractor, a new algorithm, or SOTA algorithm discovery.


## 10. Exact bounded small-graph reference

Issue #14453 now has an initial implementation in `bounded::extract_exact_bounded_pareto`. It exhaustively enumerates syntax trees from a declared finite atom/operator grammar within AST-node, AST-depth and generated-term limits, then checks membership in the supplied e-graph root class. It is exact only for that finite grammar and graph snapshot when no generation cap is reached.

The report keeps bounded grammar completeness separate from rewrite saturation completeness. This lets us compare the profile-sampled frontier against a finite known-answer reference without claiming that the e-graph itself is complete or the global Pareto frontier is known.

See [EML bounded exact Pareto reference protocol](EML_BOUNDED_EXACT_PARETO_REFERENCE_2026-12-16.md). The next comparisons are AstSize, each scalar profile, sampled Pareto, bounded exhaustive, ILP, the low-treewidth exact sparse-e-graph algorithm, pattern-aware depth-1/2 extraction, and NSGA-II under matched candidate and compute budgets.


## 10.1 Nonsupported efficient points

A further bounded fixture manually unions three candidates with structural vectors (7,0,3,4), (8,1,2,5) and (9,0,0,4). Each is Pareto-nondominated, but the middle vector cannot minimize any scalar weighted sum with positive AST-node weight and non-negative transcendental/EML weights. The inequalities required for it to beat both outer candidates are inconsistent. This gives a known-answer test of why a finite positive weighted-sum profile sweep cannot guarantee full Pareto recall.

The e-class is manually merged and explicitly synthetic; it does not prove these expressions are mathematically equivalent under the production EML theory. The useful next test is to find naturally generated, independently validated production e-graphs with non-supported points.


## 11. Updated extraction baselines after the bounded-reference implementation

The exact small-graph reference improves our ability to evaluate sampling, but does not outrank stronger existing extraction approaches. Benchmark comparisons must be objective-matched:

- **e-boost (ICCAD 2025)**: parallel heuristic DAG cost, adaptive pruning and warm-started exact ILP. Its published study reports 558× runtime speedup over vanilla ILP and 19.04% improvement over SmoothE on its own formal-verification/logic-synthesis benchmarks, plus 7.6%/8.1% area improvements in two technology libraries. These are paper-reported results, not directly transferable to EML until its DAG cost and benchmark conditions are reproduced. It is our highest-priority DAG-extraction comparator.
- **Fast and Optimal Extraction for Sparse Equality Graphs (OOPSLA 2024, Distinguished Paper)**: exact extraction parameterized by low treewidth, with a Rust implementation evaluated against ILP. This is a stronger exact comparator whenever our graphs meet its sparsity preconditions.
- **Pattern-aware extraction (2026)**: exact weighted pattern-cover extraction for templates through depth two. This is a different objective and should be compared only under matched pattern vocabularies and tiling rules.
- **Statewalk DP for effectful e-graphs (OOPSLA 2026)**: use when EML/algorithm expressions gain effects or state interactions; exactness parameterized by statewalk width, not generic expression Pareto.
- **CERES (EGRAPHS 2026 work-in-progress)**: memory-scalable rewrite scheduling; compare quality/recall under an equal memory budget. It is a workshop work-in-progress presentation, not peer-reviewed publication through ACM DL.
- **Foresight (CC 2026)**: parallel/customizable equality saturation. Compare saturation throughput and memory separately from extraction.
- **ASP for Egg extraction (EGRAPHS 2026 talk/preprint)**: include after pinning the preprint, implementation and solver configuration.

Our current four-dimensional frontier is a **tree-structure proxy**. It is not a shared-DAG cost, runtime, numerical-error, energy, proof-size or verification-time frontier. The next API revision should make objective identity part of the report and keep distinct frontiers separate.

### New paradigm: exact reference + adaptive large-instance solver

For small instances, use bounded exact enumeration or a qualified sparse/ILP solver as ground truth. For larger instances:
1. generate a diverse candidate set with profile sampling, rewrite scheduling and domain templates;
2. prune only with a logged admissible bound or a separately measured heuristic, recording every discarded candidate or its certified bound;
3. run exact solving on the reduced problem when tractable;
4. compare the final result to exact ground truth on small cases and report the measured optimality gap or an explicit UNKNOWN on larger cases;
5. use the discrepancy between sampler, exact oracle and measured downstream cost to improve the next search policy.

This is not a new claim of novelty by itself; e-boost already combines heuristic pruning and exact solving for DAG costs. Our potential contribution is a multiobjective EML-specific study that exposes unsupported Pareto points, preserves exactness/saturation scope, and evaluates whether structural, DAG, pattern, and measured objectives select different expressions.


The bounded module now implements a weighted Chebyshev selector over its exact/partial bounded frontier. On the synthetic three-vector fixture, a component-wise ideal reference and positive weights select the unsupported point B that the positive weighted-sum profiles cannot select. The selector's result inherits the report's exactness flags. This is a finite-candidate demonstration, not a universal global Pareto optimizer.

The bounded module now has a simple epsilon-constrained selector in addition to Chebyshev selection. It chooses a single objective to minimize subject to inclusive bounds on the other dimensions and returns no candidate when the bound box is infeasible. This is deliberately a selection rule over the existing bounded frontier; a full augmented epsilon-constraint enumeration algorithm remains a benchmark baseline to implement/compare, not a delivered feature.


ESACO (IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems, 2026) is another relevant extraction comparator. It combines simulated annealing local search and ant-colony global search; the paper reports up to 42× single-thread speedup against the compared GPU-accelerated approaches on its evaluated hardware-synthesis benchmarks. It should be compared as a large-instance heuristic under matched hardware, time, memory and cost objectives; it does not provide an exact global Pareto frontier. The bounded oracle should be used for small-instance precision/recall while ESACO, e-boost, and MOEA/D/NSGA-II compete under fixed compute budgets on larger cases.


The bounded reference now retains an operator histogram for every candidate separately from the current Pareto objective. The `pow2→mul` production rewrite fixture confirms a blind spot: both expressions have equal values on the existing AST-node/transcendental/EML/depth vector, but the operator histogram distinguishes Pow from Mul. This should motivate a separately versioned operator-aware objective and measured evaluator costs, not a silent change to the current objective after observing outcomes.
