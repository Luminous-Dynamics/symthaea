# Exact persistent inference v1.7

## Purpose

The existing FactorGraph::run_bp API remains the belief-propagation path. BP is exact on trees under its assumptions, but loopy BP is an approximation. This addition provides a separate finite-state exact path using dense log-domain variable elimination.

The new API lives in symthaea_factor_graph::exact. It does not change existing BP behavior or reinterpret BP convergence as exactness.

## Typed semantics

- **Hard factors** define the admissible configuration set. Their tables contain Boolean allowed values.
- **Static and dynamic potentials** are finite nonnegative multiplicative weights. They alter probability mass, not hard support.
- **Hard evidence** is a named observation slot containing None or a concrete state. An observation restricts the feasible set.
- **Causal interventions** are not implemented by this API. They require a structural causal model and must not be encoded as generic likelihood potentials.

Hard support and weighted mass are computed in separate elimination passes. The hard pass computes log completion counts; finite values indicate that at least one hidden completion exists. The weighted pass computes the exact sum-product marginal under the declared potentials.

## Persistent plan and incremental invalidation

ExactQueryPlan::compile fixes the retained variables, elimination order, factor buckets, union scopes, output scopes, and maximum table-entry budget once.

On evaluation, the plan compares current factor input tables with the previous context. A changed input marks its elimination bucket dirty, and dirty status propagates only through downstream bucket outputs. Unchanged buckets reuse their cached output tables. The hard pass is unaffected by soft-potential-only changes; hard-evidence changes invalidate the hard pass and the corresponding weighted pass.

This is an exact cache invalidation rule for the compiled bucket dependency DAG. It does not change the mathematical result. The plan is mutable and intended for sequential evaluation; it does not currently claim concurrent thread safety.

## Complexity and fail-closed behavior

Dense variable elimination remains exponential in induced width. The compiler computes the peak bucket-table size before evaluation. If the required entries exceed max_factor_entries, compilation fails with ResourceLimit; it never silently falls back to an approximate answer.

The current backend supports arbitrary positive discrete cardinalities, but dense tables can still become impractical at high arity. Sparse factors, TDD, d-DNNF, SDD and treewidth-parameterized decomposition remain future backends.

## Executable tests

The fourteen module tests cover:
- analytic correlated joint distribution;
- soft evidence changes weights but preserves hard support;
- hard evidence changes hard support;
- repeated identical context reuses all elimination buckets;
- changing one dynamic factor invalidates only dependent weighted buckets;
- zero weight versus hard infeasibility;
- ternary state spaces and hidden completion counts;
- invalid dynamic contexts;
- fail-closed table budgets;
- zero-variable scalar model;
- one-step population/economy Markov transition projection against an explicit 128-state enumeration oracle;
- exhaustive multistate projection against a direct oracle under all three elimination orders;
- hard evidence on a hidden variable and selective invalidation of both exact passes;
- exact tree marginals cross-checked against the existing belief-propagation implementation;
- latent macro-regime marginalization inducing positive dependence between employment access and supplier resilience.

## Claim boundary

This is a standard exact variable-elimination algorithm with a persistent compiled bucket schedule and dependency-aware memoization. It does not claim a new inference theorem, superiority over d-DNNF/TDD/SDD/SAT solvers, empirical economic validity, or causal identification. Benchmark claims require measured Rust executions on matched workloads.


## Economic scenario example

Run the small shared-macro-regime example with:

```bash
cargo run -p symthaea-factor-graph --example economic_macro_scenario
```

The example compares a baseline and a stress-evidence context against the same persistent query plan. It interprets the dynamic macro slot as a likelihood/scenario weight, not a causal intervention. The hidden regime induces dependence between employment access and supplier resilience after marginalization.


## Population/economy transition example

Run the synthetic one-step coupled transition model with:

```bash
cargo run -p symthaea-factor-graph --example population_economy_transition
```

The state vector contains previous employment access, supplier resilience and credit access, plus a shared latent macro regime; the query retains only next-period employment, supplier resilience and credit. The exact plan marginalizes the previous states and macro regime. A dynamic macro scenario potential changes the weighted distribution while the hard support is computed separately. The unit test enumerates all 128 full assignments and checks the eight-state projected distribution against exact elimination. This is a finite synthetic transition kernel, not an estimated real-world Markov model and not a causal policy intervention.
