# Validation and source audit

## 1. Canonical exact-rational fixture

The 2026 Trace Institute working paper *Trace Logic and Theory of Computation* gives the following three-state kernel:

\[
Q = \begin{bmatrix}
1/2 & 1/4 & 1/4 \\
1/4 & 3/4 & 0 \\
1/3 & 2/3 & 0
\end{bmatrix}.
\]

The three two-state first-return traces are:

\[
Q_{\{r,g\}} = \begin{bmatrix}7/12&5/12\\1/4&3/4\end{bmatrix},\quad
Q_{\{r,b\}} = \begin{bmatrix}3/4&1/4\\1&0\end{bmatrix},
\]

\[
Q_{\{g,b\}} = \begin{bmatrix}7/8&1/8\\5/6&1/6\end{bmatrix}.
\]

These are the v0.1 regression fixtures. They are rational-valued, small enough to check by hand, and cover every two-state observer window of the three-state chain.

## 2. Apparent discrepancy in the earlier 2025 printed example

The 2025 *Traces of Consciousness* PDF prints a different red/green/blue transition matrix and, on the following page, a displayed red/green trace. Recomputing the displayed input matrix with the displayed first-return formula yields the red/green trace

\[
\begin{bmatrix}
0.422222\ldots&0.577777\ldots\\
0.677777\ldots&0.322222\ldots
\end{bmatrix},
\]

whereas the printed output appears to give second row `0.7071, 0.2929`. These do not agree under the printed input and formula. This is recorded as an **apparent source arithmetic/typographical discrepancy**, not as a claim about author intent or an exhaustive erratum search. The v0.1 tests therefore use the later exact-rational working-paper fixture, and preserve the 2025 discrepancy as a documented source-audit item rather than silently treating either printed value as the canonical oracle.

## 3. Mathematical invariants to enforce

For every successful trace result:

- all entries are finite;
- entries are nonnegative;
- every row sums to one within the documented tolerance;
- visible state order is exactly the caller-supplied order;
- no state outside the selected observer window appears in the result;
- the linear-system residual is reported;
- hidden non-return classes fail closed rather than being renormalized away.

## 4. Trace-tower property

For nested visible windows `A ⊆ B`, where the relevant first-return kernels exist, tracing first to `B` and then to `A` should agree with tracing directly to `A` (up to floating-point tolerance). This is a core property test, not merely a screenshot comparison.

## 5. Time is not free

The trace kernel describes the next visible state, compressing all hidden excursions. A system that only stores the reduced kernel can therefore lose the duration distribution and raw compute cost of those excursions. v0.1 records the expected raw return steps. Later work should add return-time distributions, tail bounds, and raw/visible memory and time accounting. Do not equate fewer visible transitions with lower total computational cost.


## 6. Independent randomized exact-rational property run

A separate standard-library Python oracle, `scripts/property_oracle.py`, generated 250 seeded row-stochastic rational kernels (3–8 states each). It checked direct-versus-nested trace composition, stochasticity, first-hit arrival probability, non-arrival mass, and conditional expected hitting durations. Run command:

```bash
python3 scripts/property_oracle.py
```

Observed output in the authoring environment:

- PASS: 250 seeded exact-rational random kernels
- PASS: direct trace equals nested trace in every generated case
- PASS: stochasticity and first-hit mass conservation in every case
- PASS: explicit non-arrival probability for a reachable closed class
- seed = `0x52544C`

These checks validate the independent mathematical oracle and fixtures. They do **not** substitute for compiling or running the Rust implementation.


## 7. Stationary-trace and joint-duration property oracle

The exact-rational property oracle was extended to check:

- for each of the 250 seeded strictly positive Markov kernels, the base stationary distribution restricted to the selected window and renormalized is stationary for the trace kernel;
- finite-horizon joint first-return probabilities over destination and elapsed transitions preserve total probability with the remaining tail mass;
- the joint distribution accumulated through the finite horizon is bounded componentwise by the exact trace kernel, with the residual captured by the remaining tail;
- the canonical color-chain fixture has red-to-red and red-to-green joint return probabilities at durations 1 and 2 of `1/2, 1/4, 1/12, 1/6`;
- a two-state geometric-return fixture has duration PMF `1/2, 1/4, 1/8` through horizon 3 and tail mass `1/8`.

Latest local execution output:

- PASS: 250 seeded exact-rational random kernels
- PASS: direct trace equals nested trace in every generated case
- PASS: joint destination-duration kernel and tail-mass conservation
- PASS: exact geometric return-time tail fixture
- PASS: restricted stationary distribution is stationary for every trace
- PASS: stochasticity and first-hit mass conservation in every case
- PASS: explicit non-arrival probability for a reachable closed class
- seed = `0x52544C`

These are exact Python-oracle results; Rust compilation and Rust test execution remain unverified.


## 8. Reachability-aware trace domain

The Rust trace implementation now distinguishes all excluded states from the subset of hidden states that are reachable from at least one visible starting state.

- An unreachable closed hidden class is pruned from the first-return linear solve because it cannot contribute to a visible excursion.
- A reachable non-returning hidden class remains an error; the trace chain must not silently renormalize lost mass into a stochastic kernel.

The exact-rational oracle includes a chain with two visible states and a third, unreachable absorbing hidden state. Tracing the visible pair leaves its transition matrix unchanged, with the unreachable hidden component excluded from the solve. The existing reachable absorbing-class negative control still fails closed.

This is an important distinction between “some state outside the frame is non-transient” and “the selected observer process has a positive-probability non-return path.”


## 9. Exact strong-lumpability quotient checks

The Rust engine now has a `quotient` operation. It accepts only a complete, disjoint partition and verifies that all states in each source block assign the same probability mass to every destination block (within the declared floating-point tolerance). It returns the exact block-level Markov kernel when this condition holds and rejects a non-lumpable partition instead of choosing an arbitrary representative state.

Added Rust tests:
- a four-state partition with exact quotient `[[0.6, 0.4], [0.2, 0.8]]`;
- a non-lumpable negative control;
- incomplete, overlapping, and empty-block validation.

The separate exact-rational Python oracle also checks the same quotient fixture, rejects a non-lumpable fixture, and verifies that the singleton partition reproduces the original kernel exactly. This oracle check is supplementary; Rust compilation remains unverified.


## 10. Exact quotient and property checks executed in this continuation

An independent in-session Fraction implementation (not the Rust binary) reproduced:
- the four-state exact quotient `[[3/5, 2/5], [1/5, 4/5]]`;
- rejection of a perturbed non-lumpable partition;
- identity of the singleton quotient;
- direct-vs-nested trace and stationary restriction for 250 deterministic rational kernels (3–8 states each).

Observed output:
- PASS exact lumpability quotient fixture
- PASS non-lumpable negative control
- PASS singleton quotient identity
- PASS 250 exact-rational trace-tower properties
- PASS 250 restricted stationary-law properties

These results independently verify the mathematical definitions and fixtures, not the Rust source's compilation or runtime behavior.


## 11. Controller-conditioned Markov kernel checks

The Rust reference adds `MarkovKernel::under_policy`. It validates:
- at least one action model;
- one policy row per base state;
- a consistent action dimension for every policy row;
- finite probabilities in [0, 1] and row-stochastic policy distributions;
- each action-conditioned transition matrix as a valid row-stochastic kernel.

It then constructs (P^\pi(s,s')=\sum_a\pi(a\mid s)P_a(s,s')). A two-state fixture checks the induced kernel `[[0.25, 0.75], [0.5, 0.5]]`, then traces it to one visible state and checks the expected return duration of 2.5 raw steps. Negative controls cover malformed policy rows and wrong action dimensions.

This supports a memoryless state-conditioned policy. A history-dependent controller must be augmented with its sufficient internal state before this API is mathematically applicable.


## 12. Independent controller-conditioned kernel fixture

An exact-rational in-session check verified the two-state action-conditioned example:

- action 0: identity dynamics;
- action 1: state swap;
- state-conditioned policy rows: `[[1/4, 3/4], [1/2, 1/2]]`;
- induced closed-loop kernel: `[[1/4, 3/4], [1/2, 1/2]]`;
- trace to state 0: `[[1]]`;
- expected raw return duration from state 0: `5/2).

Observed:
- PASS action-conditioned kernel mixing
- PASS closed-loop first-return trace
- PASS expected return duration = 5/2 raw steps

This verifies the equation and test fixture independently, not the Rust binary.


## 13. Queue-based reachability regression

A 64-state directed cycle fixture checks:
- forward reachability from one visible state through a 63-state hidden path;
- a first-return distribution concentrated exactly at raw time 64;
- reverse reachability from a target at state 63, with conditional first-hit duration 63.

The exact-rational in-session check passed all three properties. The Rust unit test is committed, but awaits the path-scoped Cargo CI run.

## 14. CI workflow state

`.github/workflows/rtl-research.yml` is now path-scoped to this research directory. It runs:
- `cargo test --all-targets`;
- Python syntax checks;
- exact trace/handoff/property oracles;
- both synthetic pilots.

The latest GitHub Actions run observed for the updated PR head was queued. No CI result is reported as a pass until it completes.


## 15. Approximate quotient path-law bound

The approximate quotient operation is separate from exact strong lumpability.
For each source block it constructs the uniform barycentre of the concrete
states' transition mass over destination blocks and reports the maximum
within-block pairwise total-variation defect epsilon.

A coupling argument gives the finite-horizon bound
TV(Law(Y_0:H), Law(Ybar_0:H)) <= min(1, H * epsilon)
for abstract block trajectories, from any concrete initial state in the same
initial block. This is not a reward, value, optimal-policy, or hidden-state
trajectory guarantee. See APPROXIMATE_ABSTRACTION.md for the proof sketch and
assumptions.

An independent exhaustive path enumerator was run on 10,000 seeded random
row-stochastic kernels, all initial states, and horizons 1 through 4.
Observed output:
- PASS: 10,000 kernels; every start state; horizons 1..4
- largest sampled one-step TV defect: 0.747539126726
- every enumerated abstract path-law TV distance was <= min(1, H*epsilon)
- PRNG seed = 0xA770A7E

The executable oracle is scripts/verify_approximate_quotient.py. This is an
independent Python check of the theorem's finite examples, not Rust
compilation or a formal proof assistant result.


## 16. Closed-loop competence-gap pilot reproducibility

Run:
```bash
python3 scripts/closed_loop_competence_gap.py --seeds 500 --out /tmp/rtl-competence-pilot
```

The script stores per-seed route selections, predicted and true expected success,
regret, and a JSON summary. It uses a fixed PRNG seed schedule and balances
practice attempts between the two routes. The documented 500-seed report
records the offline/deployed route-ranking reversal, the insufficiency of a
first-stage-only metric, and the fact that the stagewise backward estimate
does not materially outperform the terminal route-success baseline in this
simple two-route setting.

CI runs a smaller 300-seed screening pass. These pilot metrics are synthetic
and are not comparable to OGBench or LAPA leaderboard results. They establish
a controlled diagnostic, not a claim of superior hierarchical planning.


## 17. Exact-rational time-resolved first-hit oracle

The new Rust API first_hit_time_distribution(target, horizon) returns:
- first-hit target/duration mass at t=0 through H;
- late-arrival mass after H, separately for each eventual destination;
- never-arrival mass;
- conditional expected duration given eventual arrival;
- a maximum mass-balance error.

The right-censored late-arrival bucket retains destination identity but not
the exact duration beyond H. It is not a complete tail PMF.

The independent standard-library Fraction oracle
scripts/verify_first_hit_time_distribution.py checks 2,000 seeded random
finite kernels, every base start state, arbitrary ordered target subsets, and
horizons 0, 1, 2, 5, and 8.

Observed output:
- PASS: 2,000 seeded exact-rational kernels; every start and target order
- PASS: horizons 0, 1, 2, 5, 8; target-time, late-arrival and never-arrival mass
- checked base-state instances: 7,951
- seed = 0xF17A17

This validates the mathematical fixture/oracle path, not the Rust runtime.

## 18. Composed semi-Markov handoff error-budget oracle

HANDOFF_COMPOSITION.md gives the standard sequential Markov-kernel perturbation
bound: if each edge has a uniform same-space row TV error epsilon_i, then the
composed path/outcome TV is at most min(1, sum epsilon_i). The exact-rational
test includes per-edge (next-state, duration) outcomes and an absorbing
never-arrival outcome, and compares the final (state, accumulated duration)
law.

Observed output:
- PASS: 2,000 exact-rational semi-Markov kernel compositions
- PASS: accumulated duration and absorbing non-arrival mass
- maximum observed error / sum(epsilon_i): 0.992347
- seed = 0xC04B05E

This checks a finite randomized set of examples of the composition contract.
It does not prove that unrelated RTL abstraction certificates may be added.
The composed kernels must share compatible typed state maps and outcome
metrics; see HANDOFF_COMPOSITION.md.


## 19. Destination-resolved first-return tail oracle

The return-time API now reports tail_destination_probabilities in addition
to its scalar survival tail. For each visible start and destination, the
late mass is the exact trace transition probability minus the explicit
finite-horizon joint destination/time mass.

The independent Fraction oracle
scripts/verify_return_time_tail.py checks 2,000 seeded transient-hidden
kernels, all visible starts and return destinations, and horizons 1, 2, 4,
and 7.

Observed output:
- PASS: 2,000 exact-rational transient-hidden kernels
- PASS: all visible starts/destinations; horizons 1, 2, 4, 7
- PASS: destination-resolved late-return mass equals exact trace residual
- checked base-state instances: 7,878
- seed = 0x7A11D357

This test is an exact mathematical oracle for the return PMF/tail identity;
it does not compile or execute the Rust implementation.


## 20. Compact phase-type handoff oracle

FirstHitPhaseType exposes the transient block Q, target absorption B,
non-arrival absorption C, initial mass A, direct target mass D, and immediate
non-arrival mass u. For non-target starts, the first-hit destination PMF is
D at t=1 and A*Q^(t-2)*B for t>=2. Target starts are immediate at t=0.

The exact-rational oracle scripts/verify_phase_type_handoff.py checks:
- 2,500 seeded random finite Markov kernels;
- 90,720 base start-state instances;
- all sampled target orderings;
- horizons 0 through 7;
- Q row mass + B + C = 1;
- exact agreement between A*Q^(t-2)*B and explicit path enumeration;
- eventual target mass + never-arrival probability = 1.

Observed output:
- PASS: 2,500 exact-rational kernels
- PASS: 90,720 start-state instances; all target orders; horizons 0..7
- PASS: A*Q^(t-2)*B matches exact first-hit path enumeration
- PASS: Q row mass + B + non-arrival absorption C = 1
- PASS: eventual target mass + never-arrival mass = 1
- seed = 0xFA5E

This validates the finite-state mathematical factorization independently.
The Rust API and tests still require compiler/CI verification.


## 21. Multi-destination competing-risks handoff screening pilot

Reproduction command:

    python3 scripts/competing_risks_handoff_benchmark.py --seed-start 20261218 --seeds 20 --attempts 800 --test-episodes 3000 --horizon 16 --out /tmp/rtl-competing-risks-results.json

Observed setup:
- 20 independent seeds, 800 attempts per stage source.
- 3,200 stagewise attempts; 3,200 direct composed-route attempts for the flat baseline.
- 3,000 held-out route rollouts per seed (60,000 aggregate).
- random administrative budgets in {2,3,4,6,8,12,16}; censoring fractions averaged 11.50% at stage 1 and 10.45% at stage 2.
- phase-type model receives state paths and known successor support; cause-specific survival models receive destination/time/censor records. This is not an information-matched comparison.
- the direct flat model sees an average 12,047 observed primitive transitions versus 8,014 for the stagewise data.

Results, mean over seeds:
- independent one-vs-rest marginals + simplex projection: KL 1.1459; expected multiclass Brier 0.17040; held-out NLL 3.3518; predicted deadline success 0.9282.
- proper discrete competing risks: KL 0.00964; expected Brier 0.001629; NLL 2.1368; predicted deadline success 0.5118.
- learned phase-type: KL 0.00442; expected Brier 0.001608; NLL 2.1324; predicted deadline success 0.5116.
- oracle phase-type: KL/Brier zero by construction; true deadline success 0.5465.
- flat route competing risks: KL 0.05138; expected Brier 0.001874; NLL 2.1729; predicted deadline success 0.5090.

The one-vs-rest raw event mass averaged 2.4537 for stage 1 and 2.3215 for stage 2 before projection. This is the expected failure mode of treating mutually exclusive destination outcomes as independent marginal survival events. The projection restored a normalized output distribution but did not restore predictive quality.

Paired phase-type minus stagewise competing-risks differences:
- KL: -0.00522 (95% CI [-0.00610, -0.00434]).
- NLL: -0.00437 (95% CI [-0.00508, -0.00367]).
- expected multiclass Brier: -0.000021 (95% CI [-0.000097, +0.000055]), indistinguishable from zero.

The phase-type model has a small KL/NLL advantage in this particular finite Markov environment, but its structural support graph is provided by the generator and it sees more informative interior state-path telemetry than event-only survival baselines. The Brier result is tied, deadline success remains under-calibrated, and this is not an SOTA or information-matched claim.

The script is scripts/competing_risks_handoff_benchmark.py; the full analysis and limitations are in MULTI_DESTINATION_COMPETING_RISKS_PILOT.md. The 20-seed output JSON was generated locally in this session but is not committed as a benchmark dataset.


### Additional temporal calibration metrics

The screening script evaluates cumulative incidence at every raw-time budget,
treating each destination and the residual no-target-by-budget outcome as
mutually exclusive categories. It reports:
- integrated cumulative-incidence Brier score across t=1..H;
- mean and maximum absolute cumulative-incidence error over destination/time;
- expected multiclass Brier and final-horizon deadline probability.

20-seed means:
- integrated CIF Brier: independent projection 0.056515; competing risks
  0.001199; learned phase-type 0.001251; oracle 0; flat route competing risks
  0.001252.
- maximum destination/time CIF absolute error: 0.1744; 0.0238; 0.0211; 0;
  0.0227, respectively.

The phase-type model's integrated Brier was marginally worse than the
stagewise competing-risks model, despite lower KL and NLL. This reinforces the
need to evaluate full calibration curves and multiple proper scores rather
than report a single metric.


## 22. Risk-budgeted frame/operator selection pilot

The standalone deterministic pilot is scripts/risk_budgeted_frame_selection.py.
It enumerates 27 three-stage frame/operator sequences with a declared
per-edge TV certificate and compute cost. The true per-edge kernel shifts
exactly epsilon probability mass from a slow success to absorbing failure,
so each edge's prediction-vs-truth TV is exactly the declared epsilon.

The full final law is over (success/failure, cumulative raw duration). The
oracle checks both:
- full composed outcome-law TV <= min(1, sum_i epsilon_i);
- true deadline-success probability >= max(0, predicted deadline success -
  sum_i epsilon_i).

Observed output:
- 27 candidate sequences;
- 4 feasible at total TV budget 0.08 and compute budget 8;
- all 27 full-law TV bounds passed;
- all 27 deadline lower-bound checks passed;
- 7 non-dominated Pareto alternatives, confirmed by the exact-rational oracle.

At those budgets, the risk-budgeted selector chooses balanced/balanced/
verified:
- predicted deadline success 0.738680;
- true fixture deadline success 0.698562;
- per-edge TV radii [0.025, 0.025, 0.005], sum 0.055;
- certified lower bound 0.683680;
- compute cost 8;
- full outcome-law TV 0.047365.

The risk-neutral predicted-success-minus-compute selector chooses
coarse/coarse/balanced:
- predicted deadline success 0.814320;
- true fixture deadline success 0.671164;
- summed TV defect 0.185 (violates 0.08 budget);
- lower bound 0.629320;
- compute cost 4.

All-verified costs 12 and is infeasible. The risk-budgeted selector's
heterogeneous allocation yields a slightly higher lower bound than the
all-verified sequence under the chosen compute budget.

This is a deterministic synthetic proof-of-mechanics fixture. The costs and
certificates are declared exact; no model is trained and no statistical
confidence coverage is claimed. In a data-driven implementation, add a
separate simultaneous statistical TV radius for every candidate row/operator.
A conservative Weissman bound illustration for 3 outcomes, 9 candidate
operator-stage rows, and family-wise 95% coverage gives per-row TV radii:
0.09344 at 400 samples, 0.02955 at 4,000, 0.02089 at 8,000, and 0.01671
at 12,500. The sum over three selected edges is 0.28032, 0.08864, 0.06268,
and 0.05014 respectively. This highlights the sample cost of a conservative
simultaneous confidence ledger.

The exact reproduction script writes risk-budgeted-frame-selection.json.
No Rust compiler or GitHub Actions result is claimed for this Python pilot.


The selector's Pareto dynamic program also matches exhaustive enumeration.
It composes the full success-time PMF and removes a partial sequence only
when another has no greater compute/error use and at least as high a
cumulative success probability at every raw-time horizon. Exact-rational
layer counts are:
- stage 1: 3 expanded, 3 retained;
- stage 2: 9 expanded, 7 retained;
- stage 3: 21 expanded, 14 retained.

The DP selects the same balanced/balanced/verified sequence as exhaustive
enumeration. The final lower-bound/compute/error frontier has 7 alternatives.
This gives a checked small-case DP implementation, not yet a scalability
claim; Pareto-label growth must be measured on 5–20-stage and larger option
families.

## 23. Typed stochastic certificate composition gate

The standalone reference checker is `scripts/verify_typed_certificate_composition.py`; design and limitations are in `TYPED_CERTIFICATE_COMPOSITION.md`.

It rejects composition unless paired operators have identical source/destination schemas, controller identity, target-set identity, law semantics, clock identity/unit/origin, reachable-source scope, and explicit `NEVER`. Adjacent handoffs must have matching state-schema and clock interfaces.

Each edge's TV terms must form an ordered law-digest chain from the true law to the approximate law. This forces estimation, transformation, distribution-shift and numerical-forward-error radii to be linked by explicit intermediate laws before the triangle inequality can be used. Every term must be a uniform row-TV bound on the same joint destination / elapsed raw-time / never-arrival law. Average errors, KL/Wasserstein values, right-censored laws, and residual-only numerical diagnostics are rejected.

Statistical terms require simultaneous, selection-aware coverage metadata, a candidate-set digest, a selected-pair digest, and a family-wise alpha. Distinct families are combined by a union bound and checked against a declared confidence budget. The predicted terminal event is tied to a named final state/target, raw-time deadline, clock, and composed predicted-law digest.

Local self-test: positive three-edge fixture passes with exact TV total `9/200`, total confidence alpha `3/100`, and event lower bound `31/40`; 19 invalid negative controls fail closed. These are contract-gate tests, not empirical evidence that the supplied radii are sound. The checker validates metadata/receipt linkage only; it does not authenticate digests or prove the bound derivations.

A one-run local Python 3.13.5 timing probe with two terms per edge measured approximately 0.75 / 6.26 / 71.2 / 323 ms for 10 / 100 / 1,000 / 5,000 edges. This is an uncontrolled screening probe, not a performance benchmark. Repeat on target hardware before making latency claims.

Contemporary baselines and the novelty boundary are recorded in the design note: generic assume/guarantee contracts (AGC-MAS), ExAbs-JEPA controller-conditioned achievability, Te-LAWM temporal latent actions, ICML 2026 multi-timescale SMDP models, and ERQDP risk-sensitive PMF planning are prior work. The candidate RTL question is typed, provenance-bound composition of joint destination/time/non-arrival law certificates—not generic contracts, temporal abstraction, or TV composition itself.

## 24. Independent exact and statistical TV receipt verification

Two standalone verification scripts are added and wired into CI:
- `scripts/verify_exact_tv_receipts.py` recomputes maximum row-wise TV over the complete declared source manifest with exact `Fraction` arithmetic. It verifies exact row normalization, nonnegative mass, explicit `NEVER`, operator/law/scope identity, receipt SHA-256 and claimed uniform radius.
- `scripts/verify_weissman_tv_receipt.py` checks a distribution-free family-wise finite-sample TV radius from per-source-row counts, a complete outcome alphabet including `NEVER`, candidate/selected operator identity, and the declared confidence-family size/alpha. It requires an explicit conditionally-i.i.d.-per-source-row sampling assumption.

Local exact-receipt fixture: maximum row TV (1/20), with 12 negative controls rejected. Local Weissman fixture: (k=3), (n=400), family size (M=9), (alpha=0.05); required radius approximately (0.093439), declared (0.094), with 10 negative controls rejected.

These are distinct evidence types. Exact TV verifies known finite law pairs; Weissman supplies a confidence radius for an unknown row distribution under its sampling assumptions. Neither proves that the source-state manifest covers all deployment-reachable states. Receipt digests must be anchored outside the receipt in trusted/signed provenance, and sampling assumptions must be independently justified. The scripts do not yet automatically resolve receipts from the primary typed-composition JSON; they are independently callable reference verifiers.

The finite-alphabet Weissman bound is conservative and the i.i.d. assumption may not fit adaptive rollouts. Use valid martingale/dependent-data concentration for those streams; do not report the current receipt as a valid deployment confidence interval without the required assumptions.

### Deterministic receipt mutation screen (local)

A seeded local stress run made 10,000 verifier calls: 2,500 generated-valid and 2,500 generated-invalid receipts for each verifier. Both verifiers accepted all valid cases and rejected all invalid cases (zero false accepts / zero false rejects) in 5.46 seconds on the authoring environment. Seed: `0xC3A71F1C`. This was run against the local reference implementations, not a large-scale security proof. The 100,000-case hardening target remains open.

## 25. Reachability-derived source-state manifest

Added `scripts/verify_reachable_source_manifest.py` and `REACHABLE_SOURCE_MANIFEST.md`. The verifier requires a normalized exact-rational transition row for every state in the finite kernel, verifies that all successor IDs are in the declared state universe, and performs BFS from the complete declared initial-state set using only positive-probability edges. It derives the sorted reachable-state set and the same `rtl-source-scope-v1` digest consumed by the finite-TV receipt checker. It also content-addresses the finite transition kernel.

Local fixture: four states reachable, one isolated state excluded despite a zero-probability edge to it; conservative-superset mode passes when including the isolated state. Ten invalid controls reject missing reachable states/rows, duplicate state/rows, unknown targets, negative or non-normalized transition mass, stale kernel/scope digests and invalid initial states.

This narrows the source-manifest trust gap for finite models. It does not prove that the supplied kernel bytes are the deployed model or that all deployment initial states were included; expected kernel/file digests and initial-state coverage still require trusted provenance. The verifier is wired into the RTL research workflow.

### Generated finite-kernel reachability property oracle

Added `scripts/verify_reachability_properties.py` to CI. A local seeded run checked 5,000 random finite Markov kernels (40,385 states and 247,819 transition entries) against an independent fixed-point closure oracle over positive-probability support. It recorded zero false accepts and zero false rejects in 4.85 seconds, seed `0xA1CEB00C`. The CI version runs the same 5,000-case deterministic screen.

This validates finite-graph BFS behavior over generated fixtures, including random cycles and zero-probability edges. It does not validate that a generated/supplied kernel is the real deployed model.

## 26. Unified finite-model assurance bundle

Added `scripts/verify_assurance_bundle.py` and `ASSURANCE_BUNDLE.md`. This orchestration layer derives the source scope from the finite kernel, propagates the same derived digest into the exact-TV and Weissman receipt verifiers, and requires the exact-TV and optional statistical receipts to bind a recomputed operator-pair digest derived from model, law, controller, schema, target, scope and clock identities. The outer bundle hash binds the model, receipts and their expected metadata.

Local self-test: one positive full-chain fixture passes all three layers; 17 integrated negative controls reject stale bundle identity, omitted reachable states, receipt scope/pair mismatches, unsupported statistical sampling, candidate-set mismatch, and missing receipts. The verifier is now included in CI.

The outer bundle SHA must still be anchored by a trusted signed registry. Passing this fixture does not attest the underlying kernel as deployed, and it does not establish the Weissman sampling assumptions. The bundle orchestrator is reference assurance infrastructure; it is not yet the data-production path from live Symthaea execution.

## 27. Rust-to-evidence manifest export bridge

Added `src/artifact_export.rs`, exposed by the isolated RTL crate, plus `examples/export_kernel.rs` and `scripts/build_manifest_from_rust_kernel_export.py`. Rust exports stable state identifiers, initial-state indices, each probability's shortest-roundtrip decimal spelling, and its exact binary64 bit pattern. The Python bridge verifies each decimal round-trips to the stated f64 bits, recovers the exact binary64 rational from the bit pattern, normalizes each row to an exact rational distribution, derives the reachable source scope, and emits a manifest compatible with the independent reachability and TV receipt verifiers.

The conversion reports the exact half-L1 row-renormalization delta separately; it explicitly does not label that quantity a TV distance. This matters for rows such as binary64 1/3 + 2/3 whose exact binary64 rational values do not sum to exactly one in real arithmetic. The normalized rational manifest is therefore the exact-real normalization of the exported binary64 values used by downstream proof tooling; it is not silently asserted to be byte-identical to the unnormalized floating implementation.

CI now compiles and runs the Rust example, feeds its JSON to the Python bridge, and writes the derived manifest/report/bundle kernel fragment. The Rust exporter rejects duplicate rendered state identifiers, duplicate/out-of-range/empty initial sets, malformed controller digests, invalid target sets, and invalid/non-stochastic rows. Its provenance envelope carries controller identity/semantics, state schema, target IDs and clock identity. The importer derives model and target-set digests; the assurance bundle checks those identities against the actual kernel manifest. No production Symthaea module is changed.

## 28. Controller-bound export provenance and parallel CI

The Rust export API now offers `KernelArtifactProvenance` and `export_kernel_json_with_provenance`. It requires controller ID, a 64-character lowercase SHA-256 controller digest, controller semantics, state schema, clock identity/unit/origin, and a non-empty target-state set. Target indices are checked for uniqueness/range and exported as state IDs. The Python importer verifies the metadata, derives the kernel/model digest and canonical target-set digest, and carries the provenance into the bundle kernel fragment. The bundle verifier rejects missing or mismatched model/controller/target/clock provenance.

The example controller digest is a fixture sentinel only. Real integrations must compute the digest from the canonical serialized policy/controller artifact and bind it to signed/trusted build provenance. The exporter cannot infer or prove that the caller's kernel was generated by the controller named in the metadata.

The RTL workflow is now split into parallel jobs:
- `validate`: Rust unit tests and the actual Rust example → Python kernel-export conversion bridge;
- `assurance`: Python syntax checks and all independent exact-rational, statistical, reachability and bundle oracles.

This ensures a Rust compile error no longer marks independent Python assurance checks as skipped. The export bridge still correctly depends on successful Rust compilation/execution.

### Compiler failure found and repaired

The earlier Rust workflow run `50189861625` failed at compilation because `return_time_distribution` called `trace` without the method-level `S: Clone` bound. This was corrected at `f71e7c7668b80bc878483345cec59e981d4bd7b7`. No later completed Rust pass is claimed yet; the current provenance-bound validation run remains queued.

## 29. Derived operator-pair digest

The assurance bundle now computes the operator-pair contract from the independently derived kernel digest, exact-TV law endpoints, controller digest/semantics, state schema, target-set and source-scope digests, clock identity/unit/origin, and explicit joint destination/duration/NEVER semantics. The caller must supply an identical contract and its domain-separated SHA-256; both exact and statistical receipts must bind to the computed value. The exact-TV receipt is now mandatory for establishing the true/approximate law endpoints. Two additional negative controls reject a forged pair digest and an altered clock contract, bringing the integrated suite to 15.

This hardens the identity linkage but still does not authenticate the controller digest or prove that the matrix was produced by that controller. Those identities must be rooted in signed build provenance.

The latest pair-contract self-test adds canonical key-order invariance and negative controls for stale true-law endpoint and wrong edge identity. The full integrated suite now has 17 invalid cases.

## 30. Decision-value assurance benchmark

Added \`scripts/decision_value_assurance_benchmark.py\` and
\`DECISION_VALUE_ASSURANCE_BENCHMARK.md\`, wired into the Python assurance CI job
with a 300-replicate run and JSON artifact upload. It compares point-estimate
sequence selection against post-selection simultaneous row-TV confidence
bounds and a composed deadline-success lower-bound selector over three
handoff stages.

It reports false-safe counts with Wilson intervals, true/predicted success,
compute cost, success per compute, family-wise row coverage, selected option
mix, and an explicit shift negative control. The benchmark is synthetic and
uses independent categorical row samples; its CI result is pending. It does
not establish performance on ExAbs, Te-LAWM, OGBench, physical robots or a
live Symthaea controller.

## 31. Environment- and calibration-epoch-bound certificate validity

The Rust kernel provenance API and JSON importer now require environment ID/digest, calibration data digest and data epoch. The canonical operator-pair digest includes all four fields; the integrated verifier rejects an environment digest change or calibration epoch change when the prior pair contract/receipts are reused. The integrated assurance negative-control suite has grown by two cases beyond the prior 17, covering context and calibration epoch invalidation.

This closes accidental cross-context certificate reuse when the runtime supplies correctly attested identities. It does not detect physical drift while the runtime continues to report a stale context digest. The latter needs a separate monitor or fresh audit sample process. The exporter and digest metadata remain caller-provided until connected to trusted deployment attestation.

## 32. Sequential calibration-epoch confidence

Added \`scripts/verify_anytime_epoch_confidence.py\` and
\`ANYTIME_CONFIDENCE_EPOCHS.md\`, wired into the Python assurance job with a
published JSON artifact. The script computes exact binomial repeated-epoch
false-accept probabilities under a fixed null and compares reusing a nominal
fixed-time bound against a summable alpha-spending schedule. It is a transparent
reference calculation, not an MDP confidence-sequence implementation.

The direct next baseline is Kueffner et al. 2026 (arXiv:2606.25797), whose
online MDP-specific confidence sequences report substantial sample-efficiency
improvements over union-bound approaches, plus Ryu-Wornell betting confidence
sets for categorical probability vectors. No SOTA claim is made for the
alpha-spending baseline.

## 33. Time-uniform multinomial row confidence sequence

Added \`scripts/verify_multinomial_confidence_sequence.py\` and CI artifact
\`rtl-multinomial-cs-results\`. The implementation uses the Dirichlet-mixture
likelihood-ratio e-process and Ville's inequality to construct a row-wise
confidence sequence. It converts the simplex set to a conservative TV radius
by maximizing feasible probability mass over every nontrivial subset.

The local exact DP checks previously evaluated for this script give:
- binary p=(1/2,1/2), horizon 10: exclusion probability 1/512, versus row
  alpha 0.05/9;
- ternary p=(1/2,1/3,1/6), horizon 8: exclusion probability 13/31104,
  versus row alpha 0.05/9.

The CI self-test also evaluates width against fixed Weissman and epoch-100
alpha-spent Weissman on several distributions/sample sizes. Results are
distribution-dependent: the mixture CS can be tighter for skewed/rare
outcomes, but wider for balanced ternary rows. It is not claimed uniformly
superior.

The CS assumes stationary conditionally-iid draws from each fixed row and a
predeclared candidate family. It does not protect against unmodelled
within-epoch drift. Float-based bisection is a research implementation; formal
safety use still requires outward-rounded interval arithmetic. Kueffner
et al.'s MDP-specific ValueTest remains a stronger direct comparator.

## 34. Paired decision-level confidence-sequence experiment

Added \`scripts/decision_value_confidence_sequence_benchmark.py\` and
\`DECISION_VALUE_CONFIDENCE_SEQUENCE_BENCHMARK.md\`, included in CI with
artifact upload. It compares point prediction, fixed-time Weissman and
Dirichlet-mixture confidence-sequence selection on identical sampled rows.

Local reference calculation (300 deterministic paired seeds): point predictor
had 12/300 false-safe decisions (4.0%); Weissman and mixture-CS selectors each
had 0/300, with no abstentions. Mean true success was 84.61% (Weissman) and
84.62% (mixture CS); mean selected LCB was 80.11% vs 79.98%; both used compute
cost 8. This means the mixture CS has not shown an advantage over Weissman in
this synthetic decision problem. Both used 300/300 observed family coverage,
which is not a population coverage proof. CI reproduction and powered
confirmation remain pending.

## 35. Anytime categorical transition-law drift monitor

Added \`scripts/anytime_categorical_drift_monitor.py\` and CI artifact
\`rtl-anytime-drift-results\`. It splits family alpha across baseline and
live time-uniform confidence sets, then detects drift when the empirical
centers are separated by more than the sum of their TV radii.

The local paired 100-seed calculation returned:
- zero alarms across 100 stationary runs;
- zero alarms at shift 0.025 (below power at the available horizon);
- 53% detection by 10,000 live samples at shift TV 0.05, mean delay about
  6,868 samples;
- 100% detection at shift 0.10 (mean delay 1,098 samples);
- 100% detection at shift 0.20 (mean delay 288 samples).

These are preliminary screening results, not a false-alarm proof or a
production drift guarantee. Underlying guarantee requires stationary
conditionally-iid transition draws and correct row-family allocation. The
monitor is now wired into CI for independent reproduction.

## 36. Occupancy-weighted joint-law TV composition

Added \`scripts/verify_occupancy_weighted_tv_composition.py\` and
\`OCCUPANCY_WEIGHTED_TV_COMPOSITION.md\`, with a 5,000-case exact-rational CI
property oracle. The bound weights local row TV by the reference probability
of entering that stage. An explicit rare-reach fixture gives exact composed
TV 0.0465, weighted bound 0.106, and unweighted bound 0.65. An unreachable
high-error stage contributes zero to actual TV and zero to the weighted
bound, while the uniform bound pays 1.

The result improves conservatism in staged cases but does not establish a new
general occupancy bound; prior model-based RL work already uses occupancy-
weighted transition error. General branching hierarchies require a verified
state-conditioned reference occupancy upper bound, not the current scalar
stage product.

## 37. Rare-branch occupancy decision-value benchmark

Added \`scripts/rare_branch_occupancy_decision_benchmark.py\` and
\`RARE_BRANCH_OCCUPANCY_DECISION_BENCHMARK.md\`, now run in CI for 300 seeds
with a JSON result artifact. The uniform and occupancy-weighted certified
selectors use the same objective: minimum compute subject to a deadline
success LCB >= 0.90, TV risk <= 0.05, and compute <= 8.

Local reference results:
- uniform TV sum: mean compute 6, mean true deadline success 95.33%, mean
  selected LCB 91.19%, 0/300 false-safe;
- occupancy weighted: mean compute 2, mean true deadline success 95.07%,
  mean selected LCB 92.67%, 0/300 false-safe;
- point maximum prediction: mean compute 7.98, mean true success 95.41%.

The weighted method selected coarse/coarse in all 300 seeds because the
branch entry probability is about 1.5%. In this fixture it reduces compute by
66.7% relative to the uniform certified selector. It is not a SOTA claim or a
general MDP experiment. General branching models require state-conditioned
occupancy upper bounds from the full reference kernel.

## 38. General branching-state occupancy-weighted path-law bound

Added \`scripts/verify_branching_occupancy_composition.py\` and
\`BRANCHING_OCCUPANCY_TV_COMPOSITION.md\`, wired into CI with a 2,000-case
exact-rational generated graph oracle.

The finite-state result uses
\`sum_t sum_s d_t^P(s) * TV(P_s,Q_s)\` and verifies it against exact full
trajectory distributions. Its five-state rare-branch fixture gives actual
path-law TV \(3/200=0.015\), occupancy-weighted bound \(39/2000=0.0195\),
and uniform bound 1. It also verifies a conservative componentwise occupancy
envelope propagated from empirical transition rows plus per-row TV radii.

This supports branching graphs, cycles and merges beyond the earlier
single-stage scalar reach example. The occupancy upper envelope may be
conservative; continuous/POMDP support and formal outward-rounded numerical
radii remain open. No new general occupancy inequality or SOTA superiority is
claimed.

The branching-state property oracle was strengthened to generate a third
approximate kernel R, an empirical reference centre Q, and exact row-TV radii
large enough to contain the true P rows. It verifies both:
1. exact P occupancies are componentwise bounded by the propagated confidence
   occupancy envelope at every state/time; and
2. full path-law TV between P and R is no greater than the envelope-weighted
   local operator-error sum.

The committed CI run uses 2,000 generated 2–4-state graphs with horizons
1–4. A local 200-case exact smoke check passed all occupancy-envelope and
path-law inequalities. CI result is pending.

## 39. Occupancy-aware calibration sample allocation

Added \`scripts/occupancy_aware_calibration_allocation.py\` and
\`OCCUPANCY_AWARE_CALIBRATION_ALLOCATION.md\`, wired into CI with a small
exhaustive integer-optimality check and 300-replicate family-coverage screen.

The allocator greedily assigns the next sample to the row with maximum
occupancy-weighted reduction in Weissman TV radius. For a fixed total sample
budget and equal per-sample costs, this matches the exhaustive optimum on the
small integer fixture.

For 10,000 samples, the synthetic allocation changes from 2,500 per row to
7,346 / 1,730 / 462 / 462 according to cumulative reference occupancy. The
weighted confidence radius decreases from 0.04727 to 0.03276 (30.69%). Both
equal and weighted allocation achieved 300/300 observed family coverage in the
local 300-seed screen; this is not a population coverage proof.

**Limit:** occupancy weights are exact oracle values in this experiment. The
real contribution requires conservative state occupancy upper weights from
the branching confidence-envelope pipeline, then a matched comparison with
active system identification and direct MDP-value confidence sequences.
