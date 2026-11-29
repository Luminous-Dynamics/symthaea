# CMAQ-067 — Joint acquisition–compute filtration and evidence composition

Status: first executable receipt-composition increment and research contract. This is not a detector, sensor scheduler, compute scheduler, theorem certification, statistical qualification or deployment claim.

## 1. Why this is a distinct problem

C064 and C065 adapt at different points in the observation lifecycle.

- C065 chooses which stream/sensor to acquire. That choice must precede the response whose acquisition it controls.
- C064 chooses a subset of conditional evidence actions after the registered pre-pair context is known but before the current response pair is inspected.
- C063 records the common source identity, consumed-observation identity, adaptive-decision traces and resource receipts.
- C066 supplies vector-valued dependence-only challenge distributions; it does not own the detector or this composition.

The fact that the two component policies are individually predictable does not automatically prove that their composition is predictable. The joint system needs one explicit filtration, one shared null/guarantee identity, and an unambiguous order of decisions and observations.

C067 is the integration contract at that boundary. It intentionally does not create a third scheduler.

## 2. Nested filtration and decision timeline

For one selected stream j and observation index t, define:

- A_t: the complete global history immediately before the acquisition decision. It includes all previous observations and arrivals, previous action choices, monitor states, policy and optimizer state, RNG state, known availability, and all prior evidence commits.
- J_t: the stream/acquisition decision. It is A_t-measurable or uses fresh randomness independent of the current response conditional on A_t.
- Z_(j,t): the registered pre-pair context/covariate, if it is acquired separately from the response pair.
- G_(j,t): the complete information available before the current pair is read. It includes A_t, J_t, Z_(j,t), both policy states, all selection receipts, and any independent/precommitted compute-selection randomness.
- S_(j,t), q_(j,t): the evaluated compute-action subset and normalized weights. Both are G_(j,t)-measurable.
- (X_(j,t),Y_(j,t)): the current paired responses, observed only after acquisition and compute plans are frozen.

The required event order for the two-policy path is:

    acquisition decision
        < pre-pair context available
        < compute subset and weights frozen
        < current response pair available/read
        < factor/evidence transaction committed

The first three events have to be distinguishable in the authoritative event log. If Z_(j,t) was already known from an earlier observation or metadata, its availability event can precede the acquisition decision. In either case, it must precede the compute decision.

A sensor that produces Z, X and Y as one indivisible observation cannot provide a post-acquisition Z_t to the compute policy before that same pair: the compute plan must then use only context already available before acquisition. It is invalid to inspect X_t/Y_t, decide which expert should inspect them, and describe that as predictable allocation.

Epochs in the executable crate are externally supplied monotonically ordered event stamps. The validator checks their ordering; it cannot authenticate their clock, completeness or truth.

## 3. Conditional-factor composition

Assume every action k that may be selected for stream j has a nonnegative factor F_(j,k,t), and all actions share the same registered null, filtration and score semantics. Under the local null, require:

    E[F_(j,k,t) | G_(j,t)] <= 1.

Before the response pair is observed, select a nonempty evaluated subset S_(j,t) and weights:

    q_(j,k,t) >= 0,
    sum_(k in S_(j,t)) q_(j,k,t) = 1.

The weights and subset are G_(j,t)-measurable. Then:

    H_(j,t) = sum_(k in S_(j,t)) q_(j,k,t) F_(j,k,t)

satisfies:

    E[H_(j,t) | G_(j,t)]
      = sum_k q_(j,k,t) E[F_(j,k,t) | G_(j,t)]
      <= 1.

Thus, under the shared assumptions, the per-observation convex factor is conditionally valid. A local stream wealth process is updated by H_(j,t) only when its observation is actually selected and acquired. When it is skipped under a previsible policy, its wealth remains unchanged; a skipped measurement is not a zero-valued response and is never imputed.

This is the C064 factor-allocation construction nested inside a C065 acquisition process. It is different from C062's fixed-prior mixture of accumulated expert wealth. All three are separate comparator arms.

### A critical sentinel correction

A sentinel that inspects the current X_t/Y_t pair cannot use its result to choose the expensive factor subset for that same pair under the simple C064 convex-mixture argument. That choice is outcome-dependent.

There are two safe starting designs:

1. Run the sentinel on past observations or on separately available pre-pair context, then freeze the expensive action subset before X_t/Y_t arrives.
2. Develop and independently prove a sequential conditional-factor construction in which a second factor is valid conditional on the sentinel's observed output and the expanded within-time filtration. In that design the within-time product is explicit and its conditional expectation is proved step by step. It is not licensed by the ordinary predictable convex-mixture proof.

Until design 2 has its own proof and adversarial tests, use design 1. Do not call a same-pair sentinel-triggered selector valid by analogy.

## 4. Fleet-level and local error guarantees are different

If every local stream process M_(j,t) is an e-process relative to the same global arrival-time filtration under the global all-stream null, then a fixed normalized mixture:

    E_t = sum_j pi_j M_(j,t),
    pi_j >= 0, sum_j pi_j = 1,

is also an e-process. This does not require independence between the stream processes. Ville's inequality gives:

    P_global-null(sup_t E_t >= 1/alpha) <= alpha.

This is one fleet-level global-null statement. It must not be misrepresented as strong FWER control for local stream declarations under partial alternatives.

For strong local FWER, if each stream's local process is an e-process under that stream's own true null, a frozen prior pi_j can allocate local thresholds:

    declare stream j when M_(j,t) >= 1/(alpha*pi_j).

Then Ville plus the union bound yields familywise error at most alpha over the countable/finite declared family, subject to correct local nulls, fixed inventory/prior and complete coverage of all local processes. This must be checked against C053/C065's exact hierarchy and risk-budget implementation. Do not combine this with the global-mixture claim into one vague guarantee.

CMAQ guarantee classes must remain distinct: anytime Type-I, anytime FWER, FDR, sup-FDR, fixed-horizon Type-I, EOP and ARL0/QCD have different estimands and assumptions. A portfolio may only combine factors when the factor contracts and guarantee class are compatible.

## 5. Dependence, missingness and arrival order

### Simultaneous dependent streams

Do not multiply factors for simultaneously observed streams as if they were independent. Use either:

- a joint factor with a joint conditional-mean proof; or
- a declared within-time sequential filtration in which each later factor is conditionally valid given earlier current-time observations.

The order must be fixed/predictable and appear in the trace.

### Skips, outages and informative missingness

A previsible not-selected stream receives no evidence update. A known pre-response outage also leaves its process unchanged, while being charged to coverage, acquisition overhead and blind-interval metrics.

If the probability of a response being unavailable depends on its unobserved value, the missingness mechanism is informative. The detector either needs a separately registered missingness process/factor or must state a narrower estimand. The software must not convert a missing value to zero, carry the previous reading forward, interpolate from future points, or silently remove the event from the denominator.

Unknown action outcomes are not skips. The controller remains blocked until reconciliation; no new mutation is permitted.

### Arrival-time filtration

For delayed/out-of-order streams, the process is evaluated in the order information actually arrives. Event-time values not yet received cannot influence the selector, representation, betting direction or threshold. Source identity and consumed-observation identity remain separate C063 fields.

### Population estimation

Anytime detection under adaptive selection is not population estimation. A valid local e-process does not make the adaptively sampled observations representative of the fleet. Population prevalence/mean-loss claims still require positive inclusion probabilities and the existing design-based/randomized-audit owners (C065 references #13298/#13955). Do not inverse-probability-weight e-factors or use the fleet mixture as a survey estimator without a separate theorem.

## 6. Executable increment in this PR

The dependency-light Rust crate validates:

- shared experiment, stream, observation, sequence, source, pre-pair context, null-contract, filtration and guarantee-class identity;
- the order acquisition decision < pre-pair context availability < compute decision < response-pair availability;
- a selected action has a compute receipt; a previsible skip/unavailability has no compute receipt and yields an explicit neutral no-update permit;
- unknown outcomes and outcome-dependent acquisition are rejected;
- all evaluated action IDs are unique and each action has factor-contract and representation digests;
- weights are exact integer millionths and sum to exactly one over the evaluated subset;
- action-count and declared compute-cost budgets are respected;
- a deterministic, domain-separated SHA-256 digest binds the ordered receipt contents.

This crate does not authenticate signatures, authority, RNG quality, source completeness, clock truth, conditional mean-one/supermartingale validity, physical independence or sensor correctness. The factor-contract digests must resolve to independently reviewed manifests, and an upstream verifier must authenticate all receipts before this validator is trusted.

The structural API intentionally has no access to current X_t/Y_t values. The authoritative system must still bind the decision event stamps to immutable source/event logs; a caller cannot make a post-hoc decision previsible merely by filling in earlier numbers.

## 7. Qualification programme

### Joint resource grid

Use C063's common manifest and C059's stream seed contract. Do not add another PRNG or run-plan format.

- Stream count K = 8, 32, 128, 512.
- Per-time acquisition budget L = 1, 2, 4, 8.
- Per-pair compute action budget B = 1, 2, 4, 8, 16.
- Affected-stream fraction = 0.5%, 1%, 5%, 10%, 25%, 50%, 100%.
- Context support = 0.5%, 1%, 5%, 10%, 25%; fixed, oblique, conjunction, moving and boundary cases.
- Temporal structure = abrupt, gradual, temporary, periodic, high-frequency, low-frequency, late and repeated on/off.
- Null stress = predictable context/availability drift, heteroskedasticity, serial dependence, correlated streams and delayed arrivals.
- Outages = previsible, independent, bursty, and outcome-dependent negative controls.
- Interaction = sparse, dense, simultaneous, staggered and dependence-only multivariate shifts; use C066's DGP for the last lane.

### Required matched ablations

1. Full-rate acquisition + full-information compute.
2. Full-rate acquisition + C064 adaptive compute.
3. C065 adaptive acquisition + fixed/single-action compute.
4. C065 adaptive acquisition + C064 compute allocation (joint method).
5. Round-robin and random acquisition + the same fixed detector.
6. Existing decision-focused acquisition policies from #9817/#9948/#14340 + the same C064 compute interface.
7. C057/C058/C060/C062 and faithful SCPT where their null and input format match.
8. C066 joint-response/dependence-only cases as a separate same-null stress lane.

Compare both at matched achieved error behavior and matched acquisition/compute resource budgets. Keep the two resource axes visible; a combined “compute saved” figure must not hide higher acquisition cost, and a lower sample count must not hide expensive compute per selected sample.

### Metrics

Statistical:
- global all-stream-null anytime Type-I;
- strong local FWER only where its own local-null proof applies;
- FDR/sup-FDR, fixed-horizon Type-I, EOP, and ARL0/QCD in separate guarantee-class tables;
- unconditional power and restricted delay (miss/pre-change alarm = H+1);
- p50/p90/p95 delay, worst-stream delay, event miss exposure and localization.

Acquisition/coverage:
- observations, sensor-hours, wakeups, bytes, energy with meter method, sample probability/positivity, stream coverage, starvation, maximum blind interval and outage exposure.

Compute:
- evaluated actions/factors, feature-coordinate evaluations, router comparisons, selector/RNG work, encoder inference/update work, memory and bytes, p50/p99 live-to-alarm and sustained-null latency.

Integrity:
- acquisition selection trace, compute allocation trace, pair/source/context identities, null/filtration/guarantee identifiers, C063 ResourceReceipt, unknown-outcome reconciliation and deterministic replay digests.

### Prospective gates (not achieved)

- Independent statistical review of the nested filtration and both global-null and local-FWER claims.
- No false-alarm upper-bound violation in the frozen exact-null grid.
- At least 4x fewer sensor acquisitions or compute feature evaluations in preregistered constrained cells, reporting both axes separately.
- At least 20% lower wall-clock restricted delay on three sparse/staggered alternatives against round-robin at matched achieved error and budget.
- No more than 2 percentage points worst-group power/recall loss.
- No unreported stream starvation, no blind-interval breach, and no current-pair selection negative-control pass.
- Complete C063 receipts, immutable raw outcomes and deterministic replay.

These are targets. The receipt validator and this document do not demonstrate them.

## 8. Research positioning and fair comparison

The 2026 multi-stream QCD review treats constrained sensor selection and detection as a coupled design problem, and distinguishes sparse/dense stream structures and different delay/error criteria. CMAQ should therefore include classical scan/rotate, sparse/dense CuSum-family and adaptive-sampling QCD comparators in the QCD lane where their distributional assumptions match. ARL0/WADD/CADD results do not become an anytime Type-I guarantee by reporting them beside an e-process threshold.

Recent bandit quickest-change-detection work also studies learning which stream to sample under false-alarm constraints. These are important acquisition-policy comparators, not direct implementations of CMAQ's conditional paired equality null. CMAQ's potential contribution is the composed predictable acquisition/compute/evidence receipt chain, measured against these methods on matched assumptions.

Do not compare:
- unconditional two-sample change detection as if it were conditional paired equality;
- conditional independence testing as if it were paired conditional distribution equality;
- FDR control as if it were FWER;
- ARL0/QCD as if it were finite-horizon anytime Type-I;
- a product dashboard as if it exposed the same mathematical guarantee.

The product differentiator should be proof-carrying observability: every selection, factor, budget, source scope, delay and declaration can be replayed, and the system can explain what it did not observe as well as what it did.

## References and adjacent methods

- Halme & Koivunen (2026), Multi-Stream Quickest Change Detection: Foundations and Recent Advances, Entropy 28(5), 566. https://doi.org/10.3390/e28050566
- Kartzman, Hawkins & Hale (2026), Approximately Optimal Multi-Stream Quickest Change Detection, arXiv:2601.22561.
- Huang et al. (2026), Learning Where to Look: UCB-Driven Controlled Sensing for Quickest Change Detection, arXiv:2603.28563.
- CMAQ-064 (#14321), CMAQ-065 (#14347), CMAQ-063 (#14320), CMAQ-066 (#14356), and C065's existing acquisition/observation owners.

These references are adjacent QCD baselines, not proof of CMAQ's null or theorem.
