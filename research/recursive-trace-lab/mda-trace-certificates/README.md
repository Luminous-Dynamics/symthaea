# MDA Markov Trace Certificates

Research-only integration prototype for Symthaea Recursive Trace Lab.

This subdirectory is intentionally outside the production Cargo workspace. It contains a dependency-free Python reference generator/verifier using exact rational arithmetic.

## Certificate

For a finite row-stochastic transition matrix partitioned into visible states W and hidden states H:

K = P_WW + P_WH (I - P_HH)^(-1) P_HW.

The envelope binds the exact problem payload and certificate with SHA-256. The verifier checks:
- exact rational input and row-stochasticity;
- a finite-power transience witness for P_HH;
- a two-sided inverse witness for I - P_HH;
- the Schur-complement trace kernel;
- nonnegativity and exact row sums;
- hidden exit-step and first-return duration witnesses.

SHA-256 is an integrity binding, not a signature, trusted timestamp, or external policy anchor. The Python verifier is not a formal proof assistant.

## Duration-aware trace

The first-return matrix generating function is:

F_W(z) = z P_WW + z^2 P_WH (I - z P_HH)^(-1) P_HW.

At z=1 it yields the ordinary trace kernel K. Its derivative is:

F'_W(1) = P_WW + P_WH (Y + Y^2) P_HW, where Y=(I-P_HH)^(-1).

The entries retain endpoint-conditioned first moments; row sums give expected raw return times. Nested composition differentiates the Markov-renewal Schur complement so endpoint/time correlation is not collapsed into a scalar mean.

## Run locally

Python 3.11+ standard library:

    python3 -m unittest discover -s tests -v

## Status

- Exact-rational prototype and regression tests: run locally before review.
- Combined-block-transience lemma: proof sketch and finite exact tests; Lean formalization pending.
- Rust integration and Lean comparator: not executed in this environment.
- This is not an SOTA claim.

See the research/TRACE-RESEARCH-NOTE.md document for assumptions, proof sketch, prior work, and benchmarks.
