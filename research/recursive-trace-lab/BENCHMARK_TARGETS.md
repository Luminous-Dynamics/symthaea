# RTL benchmark targets and competitive evaluation ladder

**Status: target proposal dated 2026-12-17.** The thresholds below are proposed gates, not achieved results. Baseline variance must be measured before confirmatory thresholds are locked.

## 1. What “better than state of the art” should mean

Do not optimize one headline success number. The target is a better Pareto frontier across:

- task success / return;
- sample efficiency and adaptation delay;
- predictive log score and calibration;
- raw wall time, FLOPs, memory and energy;
- frame-switch churn and handoff failure risk;
- interpretability / provenance / reproducibility.

A method only dominates when it improves at least one pre-registered primary metric by a practically meaningful amount without unacceptable regression in the others.

## 2. Mathematical correctness gates

| Gate | Confirmatory target | Failure condition |
|---|---|---|
| Stochastic-kernel validation | Every accepted row sums to 1 within declared tolerance; all entries finite and in [0,1] | Any malformed input accepted |
| First-return trace | 100% agreement with exact-rational fixtures and independent rational oracle | Any wrong matrix or silent row renormalization |
| Trace tower | Direct trace equals nested trace within (10^{-10}) on well-conditioned fixtures | A reproducible mismatch |
| Return-time kernel | Joint destination-duration mass plus destination-resolved late tail equals trace row within (10^{-10}); scalar tail equals sum of destination tails | Lost/created probability mass or wrong late-return destination |
| First-hit handoff | Target arrival and non-arrival mass match the oracle; target ordering preserved | Missing mass or false arrival |
| Strong lumpability | Exact quotient accepted only where each source-block row agrees for every destination block | Any non-lumpable partition accepted |
| Controller-induced kernel | Policy-weighted action kernels match explicit matrix mixture and rollout estimates | Action probabilities or state conditioning misapplied |
| Reachability | Reachable non-returning classes fail closed; unreachable components are pruned | False stochastic trace or false rejection |

Scale the exact-rational property tests from 250 to 10,000 seeded small kernels over time, with archived seeds and fixtures. Keep negative controls deliberately adversarial.

## 3. Numerical stability and engine performance

### Numerical targets

- Track maximum componentwise backward error max_ij |(Ax-b)_ij| / (sum_k |A_ik||x_kj| + |b_ij|), as well as absolute residual.
- Estimate conditioning (or a conservative proxy) and distinguish singularity from poor conditioning.
- For well-conditioned double-precision cases, target backward error (\le 10^{-12}); for near-singular cases, report error bounds / precision loss and fail closed when results cannot be trusted.
- Differential-test dense reference, optimized dense (e.g. faer/nalgebra), sparse and iterative solvers against exact rational fixtures and each other.
- Never call a pivot magnitude a condition number; a reciprocal condition estimate must be independently validated.

### Performance suite

Run dense and sparse matrices separately at 8, 32, 128, 512, 2,048 and larger where memory permits. Include path graphs, block chains, nearly decomposable chains, heavy-tailed degree graphs, absorbing traps, and sparse random graphs.

Measure:
- reachability preprocessing;
- factorization / solve time;
- repeated right-hand-side solve time;
- memory / allocations;
- residual and conditioning;
- return PMF horizon cost;
- tail truncation error.

The simple dense reference solver is cubic in hidden-state count. It is a correctness reference, not the desired large-scale backend. The queue-based traversal should be measured separately from the dense/sparse matrix work.

## 4. Adaptive-observer benchmark: FrameSwitch

Create a public benchmark with known ground truth, fixed train/validation/test seeds, and several families of observer transformations:

1. return windows / first-return traces;
2. exact strongly lumpable quotients;
3. approximate partitions with declared TV / bisimulation / value-error certificates;
4. observation-feature or sensor masks;
5. policy-conditioned views.

Scenarios:
- abrupt and gradual regime shifts;
- changing observation noise and missing modalities;
- overlapping and disjoint frames;
- rare long return-time tails;
- unreachable and partially reachable frames;
- controller competence changes;
- obstacles and blocked forward paths requiring backward reachability;
- noisy / heavy-tailed handoff outcomes.

### Required baselines

- full-state fixed frame;
- best fixed frame chosen on validation;
- Markov aggregation / strong lumpability;
- approximate state-abstraction bounds;
- online policy-wise free-energy abstraction;
- discounted and sliding-window UCB, plus theorem-faithful change-point bandits;
- Q-Shaped Options;
- STAC-style stable temporal boundaries;
- H-JEPA / HWM planners where the benchmark uses compatible visual world models;
- LAPA-style controller-conditioned landing adaptation;
- ExAbs-JEPA Achievability Model (discrete-time survival with first-hit/right-censored controller attempts) and PETAL effect-based executor;
- cause-specific competing-risks survival model with a joint destination-time PMF;
- Te-LAWM temporally-extended latent-action world model for offline subgoal stitching;
- FoBA-style bidirectional planning;
- Symthaea FEP / pymdp active-inference baseline;
- random and oracle selectors as negative / upper-bound controls.

The oracle may know the latent regime or true model only as an explicitly labelled upper bound.

## 5. Confirmatory application targets

After screening on synthetic environments, choose a preregistered set of OGBench tasks (e.g. PointMaze/AntMaze and Cube/Scene) plus a controlled POMDP navigation suite. OGBench has 8 environment types, 85 datasets, and official reference implementations; use its official task/dataset protocols. Do not compare to an original leaderboard if RTL changes the observation protocol.

### Proposed practical-effect gates

The following are proposed *minimum effect sizes* for confirmatory work, subject to pilot variance:

- **Task success:** at least +5 absolute percentage points over the strongest fair baseline, with paired 95% CI excluding zero.
- **Compute efficiency:** at least 10% less inference/planner compute at matched success (or success non-inferior within a pre-registered 2-point margin).
- **Adaptation:** at least 20% lower median recovery delay after a held-out regime shift without worse cumulative regret.
- **Calibration:** nominal 90% landing/reachability intervals should achieve 88–92% empirical coverage on held-out tasks; report Brier/log score and ECE as well.
- **Switch stability:** improve the success/compute Pareto frontier over STAC-style boundaries; report premature switch and stale-frame rates separately.
- **Handoff reliability:** 100% of failed/undefined/non-arrival cases are surfaced; no silent redistribution or fabricated target probability.
- **Reproducibility:** independent replay from source digest, model digest, seed, policy version and engine version.

Do not select a threshold after seeing the final test results. If baseline variance makes a threshold too small or too large, revise it on validation and freeze it before test.

## 6. Controller competence-gap benchmark

Train the high-level model on demonstrations, then evaluate the deployed low-level controller where it may land somewhere different. Compare demonstration-only predictions, controller-conditioned landing models trained on deployed-controller practice, LAPA-style attribution, and oracle landing models.

Primary measures:
- landing-distribution log score / Brier;
- calibrated prediction-set coverage;
- goal/subgoal miss distance;
- success per planner FLOP;
- correct attribution to world model vs controller vs abstraction vs handoff;
- improvement after 100, 200, 500 practice episodes.

This separates representation quality from controller competence and prevents a high-level model from claiming that a goal was reached merely because it intended to reach it.

## 7. Reporting discipline

For every experiment publish:
- source commit and repository state;
- model, controller and data digests;
- exact observation/action budget;
- hardware, compiler, accelerator and thread settings;
- environment and policy seeds;
- training, validation and test splits;
- per-seed raw result files;
- paired effects, confidence intervals and correction for multiple testing;
- negative controls and failures.

No “beats SOTA” statement unless the competitor implementations are faithful, hyperparameter budgets are matched, and the official evaluation task/protocol is followed.


## 8. New gates: certified approximate abstractions and compositional transfer

### Approximate quotient correctness

For a partition phi, compute the maximum pairwise within-block TV defect
epsilon_TV between rows aggregated onto destination blocks. The barycentric
quotient must satisfy the finite-horizon abstract-path bound

  TV(Law(Y_0:H), Law(Ybar_0:H)) <= min(1, H * epsilon_TV).

Required controls:
- exact strong lumpability returns epsilon_TV = 0;
- non-lumpable partitions are accepted only by the explicitly approximate API;
- malformed partitions are always rejected;
- compare enumerated abstract path laws with the certificate on at least
  10,000 seeded small kernels and all initial states;
- include partitions with singleton blocks, highly imbalanced blocks,
  unreachable components, and near-deterministic transition rows.

The certificate only covers abstract block trajectories. Reward/value,
policy, continuous-state, and controller guarantees require separate
assumptions and tests. A benchmark must never label the TV path certificate
as an optimal-control guarantee.

### Controller-conditioned compositional transfer

Add a held-out-composition benchmark in which training practice reveals a
subset of reusable low-level landing/skill transitions, but not every route
combination. Compare event-level transition-model composition to:
- full route-level UCB / Thompson sampling with terminal outcomes;
- support-limited route-success estimates;
- local one-step landing selection;
- full-state model and oracle.

Report practice interactions required to select the best held-out composition,
expected goal success, regret, per-stage Brier/log score, calibration of
composed goal probabilities, and compute. Publish two protocols: event-level
landing telemetry and terminal-only feedback. They must not be presented as an
information-matched comparison when their feedback differs.

### Preliminary synthetic pilots (not confirmatory)

The new closed-loop competence pilot demonstrates a route-ranking reversal
between demonstrator and deployed low-level controller. It also shows that
whole-route success feedback can match stagewise backward estimation in a
simple two-route model; therefore end-to-end success must remain a baseline.

The compositional handoff transfer pilot finds that a stagewise model can score
unpracticed combinations and is more sample-efficient than terminal-only route
UCB at small practice budgets in a deliberately factorized environment. UCB
catches up as direct route observations accumulate. The next benchmark must
violate the primitive independence assumption and equalize feedback where
possible before any claim of algorithmic superiority.


## 9. Time-resolved first-hit / semi-Markov handoff correctness

For each base start state and ordered target set, define J[i,t,j] as the
probability that the first target visit is target j at raw time t. At a
finite horizon H, distinguish:
- observed arrival: sum over t=0..H and target j;
- late arrival by destination: L[i,j](H), eventual hit at j strictly after H;
- never arrival: N[i].

The hard mass-balance invariant is:

  sum(t=0..H,j) J[i,t,j] + sum(j) L[i,j](H) + N[i] = 1.

Never-arrival must not be folded into late-arrival. Late-arrival must preserve
the eventual destination. Target states already occupied at the start must
appear at t=0. Target ordering must be preserved exactly.

Required tests:
- geometric arrival with both finite-horizon mass and a nonzero late tail;
- reachable transient states that can instead enter a closed non-arrival class;
- initial states already in the target;
- multiple target states in non-default order;
- zero horizon and horizons beyond the deterministic hitting time;
- exact-rational random kernels, every start state, and several horizons.

The current API returns a right-censored late-arrival bucket by destination.
It does not claim exact tail durations beyond H. For duration quantiles,
deadline probabilities far beyond H, or time-dependent downstream decisions,
add a phase-type representation or a formally bounded tail model.

### Time-law validation run

The independent exact-rational oracle checks 2,000 seeded finite kernels,
7,951 base-state instances, each target ordering, and horizons 0, 1, 2, 5,
and 8. Seed: 0xF17A17. The CI script is
scripts/verify_first_hit_time_distribution.py.

## 10. Sequential handoff error-budget composition

Given L typed handoff kernels K_i and approximations Khat_i with uniform
per-input row TV bounds epsilon_i, the composed outcome-law TV must satisfy:

  TV(mu K_1 ... K_L, mu Khat_1 ... Khat_L)
  <= min(1, sum_i epsilon_i).

For semi-Markov kernels, the common outcome space must retain destination,
duration (or an explicitly censored duration token), and absorbing
non-arrival. Composition should aggregate durations consistently. If later
transforms depend on elapsed time, the clock belongs in the input state and
the row-wise epsilon must be uniform over it.

Independent exact-rational composition checks run 2,000 random sequence
instances, including accumulated duration and absorbing non-arrival. Seed:
0xC04B05E. Maximum observed final TV error divided by sum of the per-edge
epsilon bounds was 0.992347. The oracle is
scripts/verify_handoff_composition.py.

Do not add error terms from different abstractions unless the typed mappings
and metrics are compatible. A block-path approximation bound is not
automatically a first-hit or control-value bound. See HANDOFF_COMPOSITION.md.


## 11. Numerical diagnostics update

The solver now reports maximum componentwise normalized backward error in
addition to absolute residual and minimum absolute pivot. A linear-solve test
checks a known 2x2 system. The pivot is explicitly not a condition estimate;
forward error remains unbounded by the current diagnostics when the matrix is
ill-conditioned. See NUMERICAL_DIAGNOSTICS.md for the exact metric, caveats,
and next requirements.


## 12. Return-time tail by destination

The return-time API now returns tail_destination_probabilities[i][j] in
addition to scalar tail_probability[i]. Each entry is the eventual visible
destination probability from the exact trace row minus the explicit
finite-horizon destination/time mass. Require:
- sum_j tail_destination_probabilities[i][j] = tail_probability[i];
- sum_(t<=H,j) joint[i][t][j] + tail_probability[i] = 1;
- observed plus late-by-destination mass matches the exact trace row;
- negative tail outside numerical tolerance is rejected, never renormalized.

A dedicated Rust fixture has a two-destination geometric hidden excursion
whose finite-horizon tail remains split across the two return destinations.


## 13. Frame-operator type/effect contract

Before a meta-policy can switch between frames, the frame registry/compiler
must reject incompatible transformations. Add negative controls for:
- stale base-model digest;
- stale deployed-controller digest;
- incompatible source/target state schema;
- lost or implicit raw-time versus visible-return clock;
- observation map falsely declared as a Markov quotient;
- history-dependent policy represented as memoryless;
- missing coupling for unrelated external models;
- missing non-arrival or censoring semantics;
- error certificates expressed in incompatible metrics or horizons.

For every valid operator, emit a receipt binding the source/target schema,
model/controller digests, assumptions, certificate, resource estimate, and
validation fixture. A changed digest invalidates the receipt. Unknown
preconditions fail closed; they never default to success.

The operator layer must be measured for overhead. Report:
- type-check / proof-check latency;
- certificate construction latency;
- receipt size and memory overhead;
- additional frame-switch delay;
- invalidation/revalidation frequency;
- decision quality with and without typed guards.

The type/effect layer is not an algorithmic SOTA claim by itself. It earns
value only if it prevents semantic errors at low overhead and improves or
preserves held-out control performance under matched budgets.


## 14. Compact phase-type handoff contract

The phase-type representation must preserve the factorization:
- Q: transitions among non-target states that can reach the target;
- B: absorption into ordered target destinations;
- C: one-step absorption into states that can never reach the target;
- A_s: initial transition mass from each base-state start into Q;
- D_s: direct one-step target mass;
- u_s: immediate one-step non-arrival mass.

For non-target starts:
- t=1: D_s;
- t>=2: A_s Q^(t-2) B;
- eventual target mass: D_s + A_s (I-Q)^(-1) B;
- eventual non-arrival: u_s + A_s (I-Q)^(-1) C.

For target starts, first hit is immediate at t=0 and post-hit transitions are
not counted. Verify Q row mass + B + C = 1 and that eventual target plus
never-arrival mass equals one.

The Rust reference exposes FirstHitPhaseType and a one-pass
destination_probabilities_through_horizon recurrence. A separate exact
Fraction oracle checks 2,500 random kernels and 90,720 start-state instances,
including all requested target orderings and horizons 0..7. Seed: 0xFA5E.


## 15. ExAbs-JEPA / competing-risks / Te-LAWM comparisons

ExAbs-JEPA is a mandatory direct baseline, not an optional related-work
reference. It already learns controller-specific waypoint achievability using
first-hit and right-censored records, a budget-conditioned discrete survival
model, calibration, ensemble disagreement, and a source-relative PETAL effect
representation. RTL must not claim those pieces as new.

Use the same low-level controller, waypoint predicate, action budget,
first-hit observation resolution, timeout/censoring protocol, preparation
episodes, model-selection split, and planning compute. Compare:
1. faithful ExAbs AM/PETAL implementation;
2. one independent AM per candidate waypoint;
3. a cause-specific competing-risks survival model with mutually exclusive
   destination events and a normalized total incidence law;
4. the finite-state phase-type RTL model;
5. a learned full-state/latent world-model planner.

Test both fixed single-waypoint achievement and **multiple competing
handoff destinations**. For each source, measure per-destination cumulative
incidence and time-to-first-hit. Independent AMs must be calibrated jointly
or projected into a valid simplex only through a declared method; otherwise
their summed probability can exceed one. RTL's possible benefit is coherent
joint mass accounting, not survival analysis itself.

Primary metrics:
- per-destination time-dependent negative log-likelihood;
- integrated Brier score and calibration by action budget;
- cumulative incidence / destination confusion;
- never-arrival and right-censoring correctness;
- probability of reaching any target by deadline;
- multi-edge composed destination-time law and end-to-end calibration;
- held-out layout/source/waypoint/controller generalization;
- controller practice interactions and inference FLOPs/latency.

Te-LAWM is mandatory for offline long-horizon goal stitching. Compare on
identical OGBench dataset/task splits and the same low-level policy. Separate
the value of multi-step action abstraction from the value of explicit
handoff-law contracts. An RTL result must improve success, stitching,
deadline risk, calibration, or compute at matched budgets; interpretability
alone is a separate engineering contribution.

No SOTA win is established by the present finite-state pilots.


## 16. Multi-destination competing-risks evaluation

A frame handoff with multiple mutually exclusive destinations is a competing-
risks event process. The event model must not fit independent marginal
survival probabilities and assume their outputs form a joint distribution.
For every source and time horizon, require a coherent cumulative-incidence
law over each destination, explicit never-arrival, and right-censoring.

Mandatory comparators:
- Aalen-Johansen non-parametric cumulative-incidence estimator;
- discrete cause-specific multinomial hazards with never-arrival as an
  absorbing cause and administrative censoring handled in the risk set;
- one-vs-rest marginal survival as a diagnostic negative control only;
- ExAbs-style controller-conditioned Achievability Model, with identical
  waypoint predicate, controller version, attempt budget, and censoring;
- learned finite-state phase-type transition model;
- full latent world model / Te-LAWM on compatible OGBench tasks;
- oracle phase-type upper bound, labelled as such.

Required metrics:
- proper joint destination-time negative log likelihood;
- integrated/time-dependent Brier score and calibration by destination and
  action budget;
- integrated cumulative-incidence Brier across all raw-time budgets and
  maximum per-destination cumulative-incidence absolute error;
- cumulative incidence per destination and competing-event calibration;
- probability-mass violation before any projection (hard failure);
- right-censoring coverage and never-arrival confusion;
- deadline success and elapsed-time quantile errors;
- composed-route KL/Brier against exact or high-precision truth;
- held-out layout/source/waypoint/controller generalization;
- primitive interactions, trajectory telemetry volume, FLOPs, latency, memory.

A post-hoc simplex projection can make independent outputs sum to one but
cannot recover the correct competing-risk dependence. Report both the raw
mass violation and any projected variant; never hide the former.

### Synthetic screening result (20 seeds; not a SOTA claim)

The phase-type model obtains mean KL 0.00442 and expected multiclass Brier
0.001608 against the exact destination-time law, compared with 0.00964 and
0.001629 for the stagewise discrete competing-risks estimator. Paired
phase-type-minus-competing-risks KL was -0.00522 (95% CI [-0.00610,
-0.00434]); expected Brier difference was -0.000021 (95% CI [-0.000097,
+0.000055]), not distinguishable from zero.

This is an unequal-information pilot: the phase-type learner receives full
state paths and a known successor-support graph, while survival estimators
receive event/time/censor records. The deadline probabilities also remain
under-calibrated (phase-type estimate 0.5116 vs true 0.5465). See
MULTI_DESTINATION_COMPETING_RISKS_PILOT.md. The result motivates a matched
confirmatory benchmark; it does not establish algorithmic superiority.

### Confirmatory targets

- 0 probability-mass violations across accepted models and composed routes.
- Destination-time calibration error no worse than the best fair baseline
  within pre-registered equivalence margins.
- At least 5 absolute percentage points improvement in held-out deadline
  success, or a statistically supported 10% compute reduction at matched
  success, before claiming practical superiority.
- 90% uncertainty-interval coverage within 88–92% on held-out transition
  matrices and controller/layout variants.
- Report 95% paired intervals over at least 30 seeds for screening and at
  least 5 independent layouts/controllers; final confirmatory sample size
  must be powered from pilot variance.


## 17. Risk-budgeted frame selection

Require a planner that optimizes a lower confidence bound on success by a
raw-time deadline, subject to explicit approximation and compute budgets.
Compare:
- risk-neutral point prediction with compute penalty;
- risk-budgeted lower-bound maximization;
- fixed coarse and fixed high-fidelity operators;
- robust/chance-constrained MDP;
- ERQDP-style PMF dynamic programming with anytime risk certificates;
- decision-aware robust MDP ambiguity sets;
- distributionally robust optimization and CVaR;
- exact oracle Pareto selector.

Hard correctness gates:
- 100% of selected sequences satisfy each operator's uniform row-TV
  precondition and compatible typed state/clock/controller contracts;
- composed full outcome-law TV never exceeds min(1, sum_i epsilon_i);
- empirical deadline-success probability never falls below the advertised
  deterministic lower bound when deterministic certificates are used;
- statistical lower bounds report simultaneous family-wise coverage over all
  candidate operators and source rows, including post-selection effects;
- transformation, statistical, distribution-shift, and numerical error
  ledgers are not combined unless their metrics and domains are compatible;
- no execution is allowed when a required certificate is missing or stale.

Practical targets on held-out controller/layout variants:
- at least 90% family-wise lower-bound coverage (and 88–92% observed
  coverage in repeated calibration studies);
- no more than 2 percentage points task-success loss versus the strongest
  fair baseline at matched compute, or at least 10% lower compute at matched
  deadline success;
- lower-bound slack (true success minus certified lower bound) reported by
  stage, frame, and risk regime; no hidden negative coverage cases;
- explicit Pareto comparisons over success lower bound, compute, and
  uncertainty budget.

### Deterministic proof-of-mechanics result

The 3-stage, 27-sequence pilot in RISK_BUDGETED_FRAME_PLANNING.md passes all
full-outcome TV union-bound and deadline lower-bound checks. At total TV
budget 0.08 and compute budget 8, the selector chooses balanced/balanced/
verified and obtains a predicted deadline success of 73.87%, true fixture
success 69.86%, lower bound 68.37%, and cost 8. The risk-neutral choice has
81.43% predicted versus 67.12% true success, violates the TV budget, and
has a lower bound of 62.93%. This is a deterministic synthetic fixture,
not a learned policy or real runtime comparison.

The pilot assumes exact declared per-edge certificates. It does not include
statistical confidence radii. A confirmatory benchmark must use simultaneous
post-selection coverage.


### Risk-budgeted selector algorithmic targets

Compare exhaustive enumeration, Pareto label-setting DP over cumulative-
incidence PMFs, budget-indexed dynamic programming, and an exact oracle.
Report:
- expanded and retained labels per stage;
- maximum PMF support and label memory;
- time to build the full Pareto set and time to answer a new deadline query;
- exact agreement with exhaustive search on small cases;
- scaling to 5, 10, 20, and 50 frame transitions;
- worst-case and average Pareto-frontier growth under correlated option
  costs, errors, and duration distributions.

A label may be pruned only with a valid dominance relation. For the current
fixed-sequence problem, a partial label dominates another only when it has
no greater compute/error use and no lower cumulative success probability
at any raw-time horizon. This is a sufficient dominance rule for all future
common stochastic continuations and all deadline queries. A weaker
single-deadline pruning rule must be re-proved for the intended future
operator family before use.

## 18. Receipt soundness and evidence provenance

Before using an uncertainty radius to authorize frame selection, require:
- exact finite-law receipts to recompute the maximum row TV with exact rational arithmetic over a complete source-state manifest;
- statistical receipts to verify family-wise confidence radii over every selected candidate/operator/source-row combination, with the full destination/time/NEVER outcome alphabet;
- expected SHA-256, model-pair, law, source-scope, candidate-set and confidence-family digests to be anchored in trusted or signed provenance external to the receipt;
- explicit sampling assumptions and a justified concentration theorem for the actual rollout/telemetry process; conditionally-i.i.d. Weissman receipts must not be applied to arbitrary adaptive dependent streams;
- zero false accepts across at least 100,000 generated invalid receipts and zero false rejects across at least 100,000 generated valid receipts before calling the contract gate hardened;
- independently derived source manifests to cover every reachable deployment state or a conservative support superset.

Report proof/receipt verification time and memory at 10, 100, 1,000, 10,000 and 100,000 edges, both cold and cached, p50/p95, with receipt size and terms-per-edge. Proposed target: p95 verifier overhead less than 1% of planning latency for deployed selection loops, without weakening any fail-closed condition. This target is not yet measured.

The current local self-tests are only small deterministic fixtures (12 exact-receipt negative controls; 10 statistical-receipt negative controls). They do not satisfy the 100k hardening gate and do not prove the expected hashes or assumptions are externally trustworthy.

### Local mutation-screening evidence (2026-12-18)

A seeded 10,000-call deterministic screen exercised the local reference implementations with 2,500 generated-valid and 2,500 generated-invalid receipts per verifier. No false accepts or false rejects occurred in this screen. This is preliminary implementation testing only; the 100,000-valid plus 100,000-invalid hardening target remains unfulfilled, and expected digest trust, manifest completeness, and sampling-design assumptions still require external evidence.

### Source-manifest derivation targets

For finite kernels, the manifest gate must derive every source row reachable from the complete initial-state set over positive-probability support; it must reject missing/unknown state rows and malformed kernels. For the true deployed model, bind the canonical kernel digest and initial-state declaration to signed build provenance. Test state counts from 10 to 1,000,000, high-outdegree kernels, cycles, zero-probability support entries, and conservative supersets. Report p50/p95 time and memory. A pass over a caller-supplied kernel alone is not deployment attestation.

### End-to-end evidence-bundle gate

Require one verifiable bundle in which kernel-derived scope, exact-law receipts, statistical confidence receipts, selected operator-pair digest and the terminal certificate all resolve to the same identities. The outer bundle digest must be externally signed or pinned. Report failure cause, stale-digest detection, and whether a candidate was correctly prevented from execution. Current work provides a finite-model prototype; automatic production receipt generation and trusted signing/attestation remain open.

## 19. Decision value of simultaneous stochastic certificates

Added \`scripts/decision_value_assurance_benchmark.py\` and
\`DECISION_VALUE_ASSURANCE_BENCHMARK.md\`. This is the first explicit
decision-quality test of the RTL assurance proposal, rather than another
receipt-parser test.

Compare:
- point-estimate selection across 20 compute-feasible 3-stage handoff sequences;
- simultaneous family-wise Weissman TV radii over all 9 candidate stage/operator
  rows, before post-selection;
- composed three-edge TV lower bounds and a minimum deadline-success LCB;
- an exact evaluator oracle over the same candidate set.

The default synthetic pilot uses 300 seeds, outcomes
\`GOAL@1/GOAL@2/NEVER\`, raw-time deadline 4, compute budget 8, family-wise
alpha 0.05, composed TV budget 0.05 and minimum success LCB 0.79. Report:
- false-safe selections and Wilson 95% intervals;
- true and predicted deadline success, mean and worst-case;
- simultaneous family coverage over all nine candidate rows;
- compute cost and successful completions per compute;
- abstention rate and oracle gap;
- selected operator mix; and
- a shift negative control that moves success mass into NEVER after calibration.

Hard interpretation gates:
- no false-safe result is called zero-risk based on 300 repetitions alone;
- the selected lower bound must cover the true deadline event under the stated
  iid row-sampling assumptions and simultaneous candidate family;
- a shifted environment must invalidate stale receipt reuse; stationary
  Weissman bounds must not be reported as shift-robust;
- compare safety/coverage and compute jointly, not success alone.

This is not an environment benchmark or SOTA comparison. The confirmatory
phase must take the same controller and candidate waypoints into OGBench and
a held-out layout/controller suite, and compare point prediction, ExAbs-AM/PETAL,
Te-LAWM, ERQDP, conventional robust MDPs and RTL. Use paired seeds, matched
sample/interaction budgets, and independently powered confidence intervals.

## 20. Certificate validity-domain and context-change testing

Every handoff certificate must bind the environment configuration digest, data
epoch, calibration dataset digest, controller digest, state schema, target set
and raw-time clock. Required negative controls change one field at a time and
prove stale operator-pair receipts are rejected.

Separately stress the runtime validity monitor with gradual and abrupt changes
that preserve the nominal schema but alter transition probabilities. Report:
- detection delay and false-alarm rate;
- missed-drift rate at TV shifts 0.01, 0.025, 0.05 and 0.10;
- recovery/revalidation compute and time;
- task success while the monitor is active; and
- behavior under unseen drift types.

A context hash is not a drift detector. It only prevents cross-context reuse
when the runtime context identity is trustworthy. Do not claim within-epoch
stationarity from a matching digest.

## 21. Repeated calibration and optional stopping

Add \`scripts/verify_anytime_epoch_confidence.py\` and
\`ANYTIME_CONFIDENCE_EPOCHS.md\`. The exact binomial fixture compares 100
independent calibration epochs under the null event probability 0.5, 50
samples per epoch, a nine-row candidate family and family alpha 0.05.

Compare nominal fixed-time Weissman receipts reused at every epoch with a
valid summable alpha-spending allocation
\`alpha_t = alpha * 6 / (pi^2 * t^2)\`. Require the probability of any
false acceptance across epochs to remain below the total alpha under the
assumed independent categorical cohort model.

Do not describe this basic alpha-spending union bound as a new theorem or
SOTA confidence sequence. The confirmatory baseline must include MDP-specific
online statistical model-checking confidence sequences (Kueffner et al. 2026),
betting-based confidence sets for categorical probability vectors (Ryu &
Wornell 2024), and robust anytime MDP learning. Compare set width, samples to
decision, update cost, coverage and downstream task decisions.

## 22. Time-uniform categorical transition-row confidence sets

Added \`scripts/verify_multinomial_confidence_sequence.py\` and
\`MULTINOMIAL_CONFIDENCE_SEQUENCE.md\`. A Dirichlet-mixture likelihood-ratio
e-process gives a confidence sequence for a stationary categorical row,
valid at arbitrary stopping times via Ville's inequality. Bonferroni across a
predeclared family covers adaptive selection among those rows.

The script converts the simplex confidence set into a TV radius by maximizing
the mass of every nontrivial subset of the joint destination/time/NEVER
alphabet. For small alphabets this is \(O(2^k)\) bisection; it must not be used
for a large alphabet without an alternative certified optimizer.

Hard tests:
- exact DP over finite count states verifies anytime true-row exclusion
  probability on binary and ternary fixtures against per-row alpha;
- compare confidence-set widths with fixed Weissman and epoch-100
  alpha-spent Weissman over balanced, skewed and rare-outcome laws;
- reject an empty confidence region by abstaining with radius 1;
- demonstrate coverage under optional stopping / adaptive revisit counts
  only when each row's observations remain conditionally iid and stationary.

The mixture CS is not uniformly tighter than Weissman. Its contribution is
time-uniform optional-stopping validity and distribution-adaptive widths. The
mandatory stronger baseline is Kueffner et al.'s 2026 MDP-specific confidence
sequences/ValueTest, not the generic Dirichlet mixture.

## 23. Paired decision value of time-uniform row confidence sets

Added \`scripts/decision_value_confidence_sequence_benchmark.py\` and
\`DECISION_VALUE_CONFIDENCE_SEQUENCE_BENCHMARK.md\`, wired into CI with a
300-replicate JSON artifact. The same per-row samples feed point selection,
fixed-time Weissman, and Dirichlet-mixture time-uniform confidence-sequence
selection. All use the same compute budget, TV budget and deadline-success
threshold.

Report false-safe decisions, family coverage, true success, selected lower
bound, compute, abstention, and stale-certificate behavior after environment
shift. The local 300-seed reference calculation found 12/300 point-estimate
false-safe choices and zero for either certificate method; the two certificate
methods had nearly identical compute and true success, while the mixture CS
had a slightly looser mean LCB. These are screening values pending CI
reproduction and a larger powered confirmation.

## 24. Runtime transition-law drift monitoring

Added \`scripts/anytime_categorical_drift_monitor.py\` and
\`ANYTIME_CATEGORICAL_DRIFT_MONITOR.md\`. The monitor compares a fixed baseline
calibration TV confidence ball with an anytime live confidence sequence. It
alarms when their centers are farther apart than the sum of their certified
radii; an empty confidence set forces abstention.

Allocate half the family alpha to the baseline and half to the live CS, then
Bonferroni across the predeclared monitored row family. Under a stationary
categorical row, an alarm can occur only if one of the two confidence sets
misses the common law. This is a validity argument for the stated iid-row
model, not an all-purpose change-point theorem.

The paired 100-seed screening run should measure false alarms at zero shift
and detection rate/delay for TV shifts 0.025, 0.05, 0.10 and 0.20. Required
confirmatory gates:
- family-wise false alarm no greater than alpha under stationary dynamics;
- detection power at each target shift with confidence intervals;
- median/p95 detection delay and missed-drift rate;
- no false "stable" declaration when the monitor simply lacks sample power;
- revalidation/abstention behavior following a drift alarm.

Context digest mismatch still invalidates immediately. A matching digest does
not establish stationarity; this monitor addresses that gap probabilistically.

## 25. Non-stationary MDP and policy-recovery comparisons

The drift monitor is only a first-line alarm; it does not adapt a controller.
The confirmatory benchmark must compare:
- RTL confidence-ball overlap monitor + fail-closed receipt invalidation;
- DARLING detection-augmented RL (piecewise-stationary MDPs);
- R-BOCPD-UCRL2 Bayesian multinomial change-point detection;
- robust anytime MDP learning / sliding-window robust MDP;
- context-aware policy adaptation and domain-randomized sim-to-real;
- N-SCORE or another statistically rigorous sequential policy comparator.

Required measures: false-alarm probability under stationarity; detection power
at TV shifts 0.01, 0.025, 0.05, 0.10 and 0.20; median/p95 detection delay;
dynamic regret; revalidation/adaptation cost; task success during recovery;
time to regain target success; and post-change false-safe choices. Use abrupt
and gradual drift, recurring regimes, policy-induced visitation shifts, and
hidden context changes that do not update the declared environment digest.

For an initial target, aim for family-wise false alarm <= 5%, >= 90% power at
TV shift 0.10 within 1,000 row samples, >= 90% power at TV shift 0.05 within
10,000 samples, and revalidation/recovery overhead < 10% of episode compute.
The current pilot does not meet the 0.05 shift target (53% detected by 10k);
that shortfall is explicitly retained as an open benchmark gap.

## 26. Occupancy-weighted joint handoff-law error certificates

Added \`scripts/verify_occupancy_weighted_tv_composition.py\` and
\`OCCUPANCY_WEIGHTED_TV_COMPOSITION.md\`, wired into CI with a 5,000-case
exact-rational property oracle and JSON artifact.

For a staged controller, local transition-law TV error is weighted by the
reference probability of reaching that handoff. The verifier retains the
complete joint output law over total raw duration and NEVER, and compares
actual composed TV against both occupancy-weighted and uniform error sums.

The confirmatory benchmark must include the uniform sum, occupancy-weighted
typed handoff law, and existing state/action occupancy-weighted model-error
methods from model-based RL. Required outcomes: tighter certificates without
coverage loss, lower samples to decision, and fewer false-safe choices. Do not
claim the occupancy-weighted inequality itself is new.

## 27. Rare-branch occupancy-weighted decision quality

Added \`scripts/rare_branch_occupancy_decision_benchmark.py\` and
\`RARE_BRANCH_OCCUPANCY_DECISION_BENCHMARK.md\`, with 300-seed CI artifact.
The selection objective is now identical for both certificate methods:
choose the least-compute plan satisfying the same deadline-success LCB and
TV-risk constraints.

Local paired reference results:
- uniform TV sum: balanced/verified, mean compute 6, mean true success 95.33%,
  mean LCB 91.19%, zero false-safe in 300;
- occupancy weighted: coarse/coarse, mean compute 2, mean true success 95.07%,
  mean LCB 92.67%, zero false-safe in 300;
- point prediction: mostly verified/verified, mean compute 7.98 and mean true
  success 95.41%.

The occupancy-weighted certificate cuts compute by 66.7% relative to the
uniform-certified selector and increases success per compute in this rare
branch fixture. This is synthetic and depends on a low branch-entry rate.
It does not show a new general occupancy theorem or beat the occupancy-aware
model-based RL literature.

## 28. General branching-state occupancy envelopes

Added \`scripts/verify_branching_occupancy_composition.py\` and
\`BRANCHING_OCCUPANCY_TV_COMPOSITION.md\`. This generalizes the scalar rare-stage
example to arbitrary finite Markov graphs with multiple paths, cycles, and
state-specific row errors.

The bound is
\`sum_t sum_s d_t^P(s) * epsilon(s)\`, where \(d_t^P\) is the reference
occupancy and \(\epsilon(s)\) the local row-TV error. For estimated reference
kernels, componentwise occupancy upper envelopes are propagated from the
empirical row plus its simultaneous TV radius. The envelopes may be loose but
remain conservative if all row certificates and the source-state manifest
are valid.

The exact-rational CI property oracle checks full trajectory-law TV on 2,000
generated 2–4-state Markov kernels with horizons 1–4. Required comparisons:
exact occupancy, conservative occupancy envelope, uniform bound, robust
occupancy-measure LP and direct MDP-value confidence sequences.

## 29. Simultaneous confidence envelopes for branching-state occupancy

The branching-state verifier now tests a confidence-based envelope, not just
known reference occupancy. A centre kernel Q and row-TV radii jointly
overapproximate the unknown reference kernel P; componentwise propagation
produces \(u_t(s)\ge d_t^P(s)\). The local path-law certificate then uses
\(\sum_{t,s}u_t(s)\epsilon_s\).

Require simultaneous row coverage, complete state support and an externally
anchored initial distribution. Stress the envelope for 2–100,000 states,
varying sparsity, cycles, branch merges and near-absorbing classes. Report
envelope looseness (sum of upper occupancies / true occupancy), TV certificate
width, compute and memory. A formally useful target is <2x excess bound on
well-conditioned benchmark graphs; near-absorbing cases may legitimately
return loose bounds or abstain.

## 30. Occupancy-aware calibration sample allocation

Added \`scripts/occupancy_aware_calibration_allocation.py\` and
\`OCCUPANCY_AWARE_CALIBRATION_ALLOCATION.md\`, wired into CI with an exhaustive
small-budget optimality check and 300-replicate simultaneous coverage screen.

For fixed total calibration budget, the allocator minimizes
\`sum_s occupancy_weight_s * Weissman_TV_radius(n_s)\`. Because the row-radius
reduction has diminishing returns, greedy allocation by weighted marginal
radius improvement is optimal for the equal-cost integer problem.

At the 10k sample budget in the synthetic four-row graph:
- equal allocation gives weighted TV bound 0.04727;
- occupancy-aware allocation gives 0.03276 (30.69% reduction);
- allocation changes from 2,500 each to 7,346 / 1,730 / 462 / 462 for
  common state S, medium state M, rare branch B and its child C.

Both schemes showed 300/300 simultaneous row coverage in the local screening
run. The occupancy weights are exact oracle occupancies in this pilot; a
deployment allocator must use verified conservative occupancy upper weights.
The weighted allocation has a larger unweighted row-radius sum by design.
