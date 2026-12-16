# EML profile-sampled Pareto extraction — research note (2026-12-16)

## Purpose

The existing symthaea-eml-egraph crate uses equality saturation to collapse equivalent symbolic expressions and currently extracts one representative with AstSize. This is appropriate for a narrow canonicalization spike, but it erases trade-offs between compact syntax, EML-basis representation, and non-native operators.

This branch adds a profile-sampled Pareto extraction API inside the existing EML/e-graph crate. It does not add a new repository or a second algorithm-discovery runtime.

## Implemented

- ParetoCostProfile: caller-selected scalar weights for AST nodes, transcendental operators and EML operators.
- extract_profiled_pareto: run the existing e-graph rewrites, extract one candidate per scalar profile, include the original expression, and compute a symbolic structural cost vector.
- Strict dominance filtering over AST-node count, transcendental operator count, EML operator count and AST depth.
- A hard claim boundary: frontier_is_complete is always false because finitely many scalar profiles cannot guarantee discovery of every non-convex/unsupported Pareto point.
- An auditable finite sample pool containing both retained and dominated candidates, plus completed saturation iteration count and egg Runner stop reason.
- Fail-closed validation of empty/duplicate profile names, zero AST-node weight and zero saturation limit.

## Regression fixture

For the expression (ln x), existing rewrite rules also expose the EML-native expansion:
(eml 1 (eml (eml 1 x) 1))

The input (ln x) is structurally smaller and has one transcendental operator. The EML-native form has more AST nodes and EML operators but no transcendental operator. Neither dominates the other under the declared structural vector, so both should survive the sampled frontier.

This is a regression of extraction choice diversity, not a proof that the rewrite is universally valid over every real/complex domain or singularity. The rewrite system's existing EML assumptions remain unchanged.

## Audit and regression controls

The returned report keeps every distinct sampled expression before dominance filtering. This is tested with `(mul 1 x)`: the original input remains in `sampled_candidates` but is removed from the frontier because the identity-reduced `x` structurally dominates it. The report also records the number of saturation iterations and the Runner stop reason, which helps distinguish saturation from a configured iteration limit.

These fields audit only the candidate pool that this profile sweep actually sampled; they do not turn the finite sample into a complete frontier or a mathematical proof.

## Why this is the right first integration

- Reuses the repository's current egg dependency, SymbolLang, and rewrite_rules().
- Keeps the feature opt-in and isolated from production conjecture verification/ranking.
- Gives Symthaea a real place to attach future measured cost profiles without claiming that AST proxies are runtime measurements.
- Creates a direct test seam for a later Rust implementation of typed mechanism cost profiles and evidence-backed selection.

## Related work and gap

- E-graph equality saturation commonly relies on scalar extraction; egg's standard CostFunction is single-objective.
- Exact optimal extraction is a nontrivial graph optimization problem. The sparse-e-graph extraction literature (OOPSLA 2024) provides an important exact algorithm baseline for bounded-treewidth cases: https://doi.org/10.1145/3689801.
- Pattern-aware extraction has also been studied as weighted pattern cover on AND-OR DAGs: https://www.mdpi.com/1999-4893/19/5/377.
- Algorithm-discovery systems now include whole-program evolutionary design (A2DEPT), meta-evolution (EvoX), contract/tool-library heuristic portfolios (LACE), and online state-conditioned redesign (OnDesign). Symthaea should not claim novelty for generic evolutionary search, contract-driven heuristic composition or online LLM design.
- The 2026 systematic review of 33 primary studies reports that only four include mathematical verification, two evaluate on physical hardware, and one tests discovery novelty rather than recombination. This reinforces the value of independent verification, novelty controls, and measured cost protocols rather than another candidate generator.

## Next experiments

1. Add candidate-pool audit receipts: input digest, rewrite-rule-set digest, runner stop reason, profiles, all sampled terms, and all structural cost vectors.
2. Add exact or bounded multiobjective extraction for small e-graphs as a comparator against the profile sweep; do not call the sweep complete.
3. Introduce measured (rather than manually weighted) costs only after pinning hardware, compiler, repetitions, warmup, cache state and evaluator version.
4. Compare AstSize extraction, profile-sampled extraction, exhaustive small-graph Pareto enumeration, and exact sparse-graph extraction on fixed e-graph fixtures.
5. Add domain assumptions and a separate proof/verification layer before any extracted expression is promoted as mathematically valid.
6. Integrate into discovery reports only after opt-in ablations show improved useful candidate diversity or downstream verification/optimization quality.

## Claim ceiling

This branch adds an opt-in sampled extraction method and a regression fixture for one EML expression. It does not establish a complete Pareto frontier, new mathematical identity, measured performance benefit, algorithm-discovery SOTA result, or production readiness.
