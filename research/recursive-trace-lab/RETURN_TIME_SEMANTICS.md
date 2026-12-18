# First-return duration distributions and the Markov-renewal view

**Status: finite-state mathematics and research implementation.** The v0.1 Rust prototype exposes a finite-horizon joint destination/duration distribution for the next return to an observer window. This is separate from the trace transition kernel and avoids treating an average return duration as a complete temporal description.

## 1. Setup

Let (P) be a finite row-stochastic kernel, with visible observer window (W) and hidden complement (H). Partition:

\[
P=\begin{bmatrix}P_{WW}&P_{WH}\\P_{HW}&P_{HH}\end{bmatrix}.
\]

Assume the hidden block is transient, so the next return to (W) occurs almost surely.

Let (T) be the number of raw transitions from a visible state until the next return to (W). The trace kernel is the time-compressed transition matrix:

\[
P^W=P_{WW}+P_{WH}(I-P_{HH})^{-1}P_{HW}.
\]

It sums over all possible hidden excursions, but by itself does not state how long those excursions take.

## 2. Joint destination-duration kernel

For visible states (w_i,w_j\in W), define

\[
K_{ij}(t)=\Pr(X_T=w_j,\ T=t\mid X_0=w_i).
\]

The exact finite-step terms are:

\[
K(1)=P_{WW},
\]

and for (t\ge2):

\[
\boxed{K(t)=P_{WH}P_{HH}^{t-2}P_{HW}.}
\]

This is a Markov-renewal (semi-Markov) kernel over the visible states: the next visible state and the elapsed raw time are jointly distributed.

Summing over all durations recovers the trace kernel:

\[
\sum_{t=1}^{\infty}K(t)=P_{WW}
+P_{WH}\left(\sum_{k=0}^{\infty}P_{HH}^k\right)P_{HW}
=P^W.
\]

The probability generating matrix is:

\[
\mathcal K(z)=zP_{WW}+z^2P_{WH}(I-zP_{HH})^{-1}P_{HW}.
\]

## 3. Duration marginal and tail

For a starting visible state (w_i), the duration probability mass function is:

\[
d_i(t)=\sum_{j\in W}K_{ij}(t).
\]

The finite-horizon survival tail is:

\[
\Pr_i(T>n)=1-\sum_{t=1}^{n}d_i(t).
\]

The v0.1 API returns:
- the marginal duration probabilities up to a caller-specified horizon;
- the joint destination-duration probabilities up to that horizon;
- the remaining tail mass after the horizon;
- the remaining tail mass resolved by eventual visible destination, obtained by subtracting finite-horizon destination/time mass from the exact trace row.

The late-tail destination is known, but its exact duration beyond the horizon is not retained by this finite-horizon API. It does not claim a certified numerical error bound on the tail beyond the computed mass. Later versions should add conditioning-aware error bounds, interval enclosures, phase-type tail evaluation, and quantile estimates.

## 4. Expected return time

The existing exact linear-solve implementation returns the mean:

\[
\boxed{\mathbb E_i[T]=1+P_{iH}(I-P_{HH})^{-1}\mathbf 1.}
\]

The PMF is useful for quantiles, tail probabilities, hazard functions, and risk-sensitive objectives; the mean alone can conceal a long-tail delay distribution.

## 5. Stationary distribution invariant

For an irreducible finite Markov chain with stationary row distribution \(\pi\), the stationary distribution of the trace chain is the base stationary distribution restricted to (W) and normalized:

\[
\boxed{\pi^W_i=\frac{\pi_i}{\sum_{j\in W}\pi_j},\quad i\in W.}
\]

This is the embedded-chain / return-chain invariant (also related to Kac's recurrence formula). It is a strong independent property test for the trace implementation. It requires a well-defined stationary distribution and the stated irreducibility/return assumptions; do not apply it blindly to reducible chains with multiple stationary distributions.

## 6. Why this matters for adaptive observers

Two windows can have similar transition entropy but very different return-time tails. A frame selector that only optimizes expected duration may still expose an agent to rare, very long periods without an observation.

The visualizer and benchmark should therefore expose:
- the joint (K_{ij}(t)) matrix over selected horizons;
- marginal return-time PMFs;
- survival/tail curves;
- destination conditioned on duration;
- mean, median, high quantiles, and expected raw compute;
- trace residual and hidden-block conditioning diagnostics.

This supports temporal-risk-aware frame selection and provides an explicit bridge from first-return trace chains to Markov-renewal decision processes. It does not by itself specify a policy or prove an adaptive controller is superior.
