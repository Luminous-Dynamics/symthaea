# Operator-aware EML Pareto frontier v1

## Motivation

Issue #14461 was opened after the bounded reference exposed a structural blind spot: the production rewrite `(pow x 2) → (mul x x)` yields two equivalent expressions with the same legacy four-dimensional cost vector:
- AST nodes
- transcendental operator count
- EML operator count
- AST depth

The expressions are not thereby established to have equal runtime, numerical behavior, proof cost, or implementation semantics. The bounded candidate now retains a full operator histogram so this distinction is observable.

This branch introduces a separate objective version rather than silently changing the meaning of the existing frontier.

## Objective

`operator-aware-v1` minimizes twelve integer dimensions:

1. AST nodes
2. AST depth
3. Add count
4. Div count
5. EML count
6. Mul count
7. Pow count
8. Sub count
9. Exp count
10. Ln count
11. Sin count
12. Sqrt count

The dimensions are deliberately unweighted and non-compensatory. Candidate A dominates B only when it is no worse in every dimension and strictly better in at least one. An expression with fewer Pow operators but more Mul operators is not automatically considered better; it remains a trade-off unless another candidate is no worse in both dimensions.

The objective uses exact syntactic counts. It is not a measured execution cost or numerical semantics model.

## Implementation

`extract_operator_aware_frontier(&BoundedParetoReport)`:
- reads the exact bounded report's complete `equivalent_candidates`, not just its legacy four-dimensional frontier;
- maps every candidate's AST/depth and retained operator histogram into the twelve-dimensional vector;
- computes a second nondominated set;
- uses deterministic sorting for reproducible output;
- carries the original bounded enumeration completeness, grammar exactness, Runner saturation status and exactness scope unchanged;
- rejects inputs above 5,000 candidates before the O(n²) dominance scan.

The legacy four-dimensional report remains unchanged. Both objective frontiers can be compared over the same candidate universe, avoiding differences caused by candidate sampling.

## Known-answer fixture

The production rewrite rule `pow2-to-mul` yields:

| Candidate | AST nodes | Depth | Pow | Mul |
|---|---:|---:|---:|---:|
| `(pow x 2)` | 3 | 2 | 1 | 0 |
| `(mul x x)` | 3 | 2 | 0 | 1 |

Under the legacy vector, the cost tuples are equal. Under `operator-aware-v1`, neither dominates the other because the Pow and Mul dimensions trade off. The operator-aware frontier therefore retains both expressions.

This result says only that the declared syntactic objective distinguishes the operator inventories. It does not claim one operator is faster, more accurate, safer, or cheaper to verify.

## Exactness and limits

The operator-aware frontier is exact only over the candidates actually present in the supplied bounded report. Its completeness flags are copied from that report:
- if bounded grammar enumeration was truncated, operator-aware exactness remains false;
- if the Runner did not saturate, saturation completeness remains false;
- the new objective never repairs missing candidates or upgrades the source exactness claim.

The 5,000-candidate cap is a resource guard for the current O(n²) nondominance calculation. Above it the function returns an error rather than silently truncating the candidate universe.

## Validation plan

The focused egg 0.10 harness adds three tests:
- Pow/Mul have equal legacy costs but both survive the operator-aware frontier with distinct histogram counts;
- bounded enumeration and saturation flags propagate unchanged;
- a candidate pool above the hard cap is rejected.

Run the focused workflow and report format/test status separately from broader workspace CI.

## Next objective families

This is not a shared-DAG cost model. Follow-on profiles should remain distinct and versioned:
- `dag-cost-v1`: unique shared nodes under a pinned DAG reconstruction and common-subexpression policy;
- `measured-execution-v1`: runtime/latency/energy with pinned hardware, compiler, runtime, warmups, repetitions and uncertainty;
- `numerical-quality-v1`: error bounds, conditioning, domains and acceptance tolerances;
- `verification-cost-v1`: proof size, checker time, memory and timeout/failure rates;
- pattern-coverage objectives with pinned template vocabulary and overlap/tiling rules.

Each should produce its own frontier and exactness statement. Do not combine incompatible or safety-critical dimensions into one score.
