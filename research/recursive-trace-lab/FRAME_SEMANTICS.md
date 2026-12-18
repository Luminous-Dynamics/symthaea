# Observer-frame semantics: separate trace, quotient, and observation

**Status: conceptual contract for RTL.** The term “observer frame” must not be used as if every change of representation were the same mathematical operation. This document separates the operations and identifies what the Rust reference engine currently implements.

## 1. Three distinct mathematical objects

Let the latent finite process have state space (S) and row-stochastic kernel (P).

### A. Return window / first-return trace

A return window is a subset (W\subseteq S). The observer records the process only at successive visits to (W).

\[
P^W=P_{WW}+P_{WH}(I-P_{HH})^{-1}P_{HW},\qquad H=S\setminus W.
\]

This changes the time index: one transition of the traced chain may represent multiple raw transitions. The joint kernel (K_{ij}(t)) must be retained when raw elapsed time matters.

**Implemented in `rtl-math`:** exact finite first-return trace, return-time PMF/tail, and joint destination-duration probabilities, subject to stated transience/numerical conditions.

### B. State partition / quotient abstraction

A partition (mathcal C=\{C_1,\ldots,C_m\}) groups latent states into abstract equivalence classes. The abstraction map is (phi:S\rightarrow\{1,\ldots,m\}).

A time-homogeneous exact quotient exists when the partition is strongly lumpable:

\[
\sum_{z\in C_j}P(x,z)=\sum_{z\in C_j}P(y,z)
\quad\forall x,y\in C_i,\forall C_j.
\]

Then the quotient transition matrix is well-defined:

\[
\bar P_{ij}=\sum_{z\in C_j}P(x,z),\quad x\in C_i.
\]

This does **not** wait for a return to a subset. It changes state identity while retaining one base time step. If strong lumpability fails, an approximate quotient needs a declared metric, weighting distribution, and explicit error bound; choosing an arbitrary representative row is not a valid exact Markov model.

**Implemented in `rtl-math`:** validation and construction of exact strongly lumpable finite partitions. Approximate quotienting and its bounds remain future work.

### C. Observation / sensor map

An observation model is a conditional distribution:

\[
O_f(o\mid s)
\]

It determines what the observer receives while the latent process continues to evolve under (P). Selecting a sensor, feature set, crop, telemetry stream, or modality does not itself change the latent transition matrix.

For a partially observed process, the controller's sufficient state is typically a belief:

\[
b_t(s)=\Pr(S_t=s\mid o_{0:t},a_{0:t-1}).
\]

Changing observation models changes the Bayesian update and information available to the controller. It does not automatically imply first-return trace or state aggregation.

**Not yet implemented as an RTL observation-model engine.** Symthaea FEP already has observation likelihood matrices; an adapter must preserve their meaning.

## 2. Policy-conditioned abstractions are another axis

An abstraction may preserve values only for a particular policy, goal, option, or action set. This is weaker than strong lumpability and can still be useful for decision-making.

Q-Shaped Options (QSO) explicitly learns different state abstractions at different hierarchical levels, using low- and high-level Q functions to preserve distinctions relevant to control while discarding distinctions irrelevant to higher-level decisions. Online policy-wise state abstraction with free-energy-based selection is another direct comparator. These methods mean “recursive abstraction” alone is not a novelty claim.

RTL should record the preservation contract of every frame:
- **dynamics exactness:** exact transition law preserved;
- **return exactness:** first-return law preserved;
- **policy/value exactness:** optimal decisions or value preserved under stated policy/goal assumptions;
- **observation fidelity:** statistical information retained under a declared observation model;
- **approximation:** explicit error metric and bound.

## 3. A typed frame registry

Do not represent every frame as a list of state indices. Use a tagged, versioned descriptor:

- `ReturnWindowFrame`: ordered subset (W\subseteq S), return semantics, transience status.
- `PartitionFrame`: total disjoint partition (mathcal C), strong-lumpability result or approximate error certificate.
- `ObservationFrame`: sensor/feature model (O_f(o\mid s)), costs and calibration.
- `PolicyViewFrame`: state abstraction valid only relative to a policy/goal/option and its preservation guarantee.
- `ExternalModelFrame`: distinct model, requiring explicit coupling/transport before any handoff.

Each frame stores the base-process or model version, source digest, semantic type, mapping, assumptions, and validation evidence. A frame switch must name the transform and its semantics; a target frame ID is insufficient.

## 4. Composition rules

The order of transformations matters. A quotient of a trace chain is not generally identical to the trace of a quotient chain. A sensor projection followed by belief update is not the same as a first-hit handoff. The registry should make each operator typed and reject compositions without a declared map.

Potential useful laws and tests:

1. **Trace tower:** for nested return windows (A\subseteq B\subseteq S), tracing to (B) then to (A) agrees with tracing directly to (A), under return assumptions.
2. **Quotient exactness:** strong lumpability guarantees a Markov quotient at the original time step.
3. **Trace/quotient commutation:** test only under sufficient compatibility conditions; do not assume it generally.
4. **Observation composition:** composing sensor maps must preserve conditional probability normalization and carry calibration/error metadata.
5. **Handoff consistency:** every transform returns target distribution, non-arrival probability if applicable, duration/cost, and provenance.

## 5. The research opportunity

The stronger proposal is not simply “an agent with recursive policies.” It is a **typed algebra of observer transformations** with measurable preservation contracts.

An adaptive controller chooses among transformations that answer different questions:
- Should I wait for a return to a smaller event set?
- Should I merge states that are behaviorally equivalent?
- Should I change the sensor/feature distribution?
- Should I use a policy-specific abstraction?
- Should I switch to another model under an explicit coupling?

A meta-controller can compare these alternatives only after their semantic and cost contracts are made commensurable. This is where RTL may add value beyond standard HRL, adaptive abstraction, and active inference.

## 6. Current status

| Operation | Status |
|---|---|
| First-return trace over finite subset | Rust reference implemented |
| Joint return-time/destination kernel | Rust reference implemented |
| First-hit handoff between windows | Rust reference implemented |
| Exact strong-lumpability quotient | Rust reference implemented |
| Approximate quotient with finite-horizon TV certificate | Rust reference added; compiler/CI verification pending |
| Sensor/observation model switching | Adapter/design task |
| Policy-conditioned abstraction | Comparator + formalization task |
| Typed recursive frame registry | Design task |
| Unified frame-selection controller | Not yet demonstrated |


## 7. Approximate quotient certificate update (2026-12-17)

The Rust research crate now contains a distinct approximate quotient operation.
It builds a uniform barycentric transition row for each partition block and
reports the maximum pairwise within-block total-variation defect epsilon.
For abstract block trajectories over H transitions, the accompanying
coupling certificate is min(1, H * epsilon).

This does not weaken exact strong lumpability. The exact quotient API still
rejects non-lumpable partitions. The approximate operation is explicitly
marked approximate and does not claim reward, value, optimal-policy, hidden-
state trajectory, or controller-competence preservation. See
APPROXIMATE_ABSTRACTION.md for the definition, proof, limitations, and
independent random-kernel path-law check.
