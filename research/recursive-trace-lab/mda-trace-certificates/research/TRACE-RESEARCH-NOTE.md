# Trace certificates: transience reduction and duration-aware composition

## 1. Combined-block transience lemma

Let a finite nonnegative matrix be partitioned as B = [[A,E],[C,D]].

Assume finite-power transience: for some N, every row sum of B^N is strictly below one. Then:
1. A is transient.
2. S = D + C(I-A)^(-1)E is transient.

For the first claim, A^N counts only paths that remain in the first block. Since B is nonnegative, A^N is entrywise bounded by the corresponding principal block of B^N. Its row sums are therefore strictly below one.

For the second, B^N 1 < 1 implies the Neumann series R=(I-B)^(-1)=sum(k>=0)B^k converges and is nonnegative. Put t=R1=(t1,t2)>0. Then (I-B)t=1. The first block equation gives t1=(I-A)^(-1)(1+E t2). Substitution into the second yields:

(I-S)t2 = 1 + C(I-A)^(-1)1 > 0.

Thus 0 <= S t2 < t2. In the weighted infinity norm induced by t2, S is a strict contraction. Finite dimensionality then gives an integer n such that S^n 1 < 1, which is precisely finite-power transience.

This would reduce the three transience hypotheses of the related Lean trace-tower theorem to the single combined hidden-block condition. It is a proof sketch, not yet formalized in Lean; zero-dimensional blocks and Mathlib matrix conventions require explicit treatment.

## 2. Duration-aware trace

For P partitioned as [[A,B],[C,Q]], the matrix-valued first-return PGF is:

F(z) = zA + z^2 B(I-zQ)^(-1)C.

Let Y=(I-Q)^(-1). Then:
- F(1)=A+B Y C, the ordinary trace kernel.
- F'(1)=A+B(Y+Y^2)C, the endpoint-conditioned first-moment kernel.

The (i,j) entry of F'(1) is E[T 1{first visible return is j} | start i]. Its row sum is the expected raw return time from i. Keeping this matrix, rather than only a scalar duration per source state, preserves correlation between return time and return destination.

For a nested Markov-renewal kernel partitioned into U and J, tracing J uses the same Schur-complement formula at the PGF level. Differentiating the matrix-valued Schur complement gives the nested first-moment composition law implemented in the reference prototype.

## 3. Relation to prior art

This is not a claim to invent stochastic complementation or Markov-renewal theory. Relevant prior work includes:
- C. D. Meyer (1989), “Stochastic complementation, uncoupling Markov chains, and the theory of nearly reducible systems,” SIAM Review 31(2), 240–272, DOI 10.1137/1031050.
- R. Pyke (1961), “Markov Renewal Processes: Definitions and Preliminary Properties,” Annals of Mathematical Statistics 32(4), 1231–1242, DOI 10.1214/aoms/1177704863.
- Kshirsagar and Gupta (1970), “A Note on the Matrix Renewal Function,” DOI 10.1017/S1446788700009150.
- Ben Cassie, MIT-licensed velvetmonkey/trace-logic-lean, Phase 5: finite-state Lean formalization of trace-tower composition under explicit transient-hidden-block hypotheses.

The proposed contribution is a compact exact-rational certificate protocol, explicit proof-obligation boundaries, and direct/nested tests for both endpoint distributions and first-return times in Symthaea RTL Lab.

## 4. Benchmarks

1. Reproduce exact rational published trace fixtures.
2. Compare direct and nested trace kernels exactly.
3. Compare direct and nested endpoint-conditioned first moments exactly.
4. Test 40+ seeded transient block decompositions with a fixed seed.
5. Mutation-test problem partitions, inverse witnesses, transience exponents, and matrix moments.
6. Compare dense exact rational and bounded floating/interval implementations only after exact agreement gates pass.
7. Compare flat Markov, lumpability/state aggregation, SMDP/Options, and current RTL selector under matched information and compute budgets.
8. Report visible-event and raw-time objectives separately; do not silently optimize one at the expense of the other.

## 5. Qualification boundary

Passing Python tests validates this finite reference implementation only. Formal theorem correctness requires Lean compilation and kernel checking. Paper/source fidelity requires separate semantic review. Mycelix authority receipts can record who submitted and accepted a mathematical evidence event; they do not certify mathematical truth.
