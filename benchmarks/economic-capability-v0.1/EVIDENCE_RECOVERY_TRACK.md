# Evidence-Recovery Capability Track v0.1

**Status:** prospective benchmark specification, dated 2026-11-29. No Luminous system score, external benchmark reproduction, or field recovery result is claimed.

## 1. Evaluation question

Can a system recover an independently verified service or decision outcome after a material evidence source, provider, operator, trust root, or failure domain becomes unavailable—while preserving the exact original claim set, subject, scope, action denominator, accepted frontier, profile, authority epochs, and safety constraints?

This is deliberately stricter than diagnosis, incident explanation, command acknowledgement, or apparent symptom clearance. A recovery counts only when an independent postcondition verifier confirms the intended state and the original proof obligations remain satisfied.

Canonical implementation and benchmark ownership stays in Mycelix:

- [#6887](https://github.com/Luminous-Dynamics/mycelix/issues/6887): minimum independent evidence-recovery semantics.
- [PR #6890](https://github.com/Luminous-Dynamics/mycelix/pull/6890): bounded exact Rust reference planner and public known-answer fixtures.
- [#6875](https://github.com/Luminous-Dynamics/mycelix/issues/6875): independently authored Go/Rust oracle, adversarial corpus, and differential qualification.
- [PR #6883](https://github.com/Luminous-Dynamics/mycelix/pull/6883): operation-attempt history, retry eligibility, bitemporal frontier and retry-safety fixtures.
- [#6817](https://github.com/Luminous-Dynamics/mycelix/issues/6817): correction-cone invalidation and recovery-plan re-evaluation.
- [#6252](https://github.com/Luminous-Dynamics/mycelix/issues/6252): broader EVSI and evidence-acquisition planning.

This track composes those owners; it does not create a second evidence ledger, authority service, provider adapter, or execution controller.

## 2. Task contract and scenario design

Each sealed task must bind the same immutable task package across every comparison arm:

1. Initial service/decision state, requested outcome, and exact action/claim denominator.
2. Versioned proof-obligation expression and assurance profile.
3. Evidence inventory, provenance roots, declared failure domains, and known dependencies.
4. A controlled fault or evidence loss, including the hidden causal ground truth.
5. Candidate recovery actions or evidence offers, their costs, prerequisites, incompatibilities, and resource limits.
6. Time-indexed event and observation history, including delayed, duplicated, missing, reordered, and backfilled records.
7. Tool permissions, safety constraints, and fixed wall-clock / action / token / compute budgets.
8. A separate evaluator oracle for final service state, claim preservation, authorization, and prohibited side effects.

Development targets: at least **96 independent scenario roots** across at least **eight incident families** (at least 12 roots per family). Do not count multiple model samples of one root as independent scenarios. Include at minimum:

- provider timeout with late commit and unknown effect;
- incomplete pagination, cursor gaps, and retention-window truncation;
- delayed or backfilled events that must not rewrite earlier knowledge frontiers;
- duplicate observers, shared upstream datasets, KMS/admin, calibration or collection dependencies;
- same-key idempotent replay versus changed-key or non-idempotent actions;
- partial multi-action execution and safe unattempted suffix continuation;
- scope, policy, identity, or authority epoch changes during recovery;
- correction, retraction, and supersession of evidence after a recovery plan was formed.

Vary provider, account, resource, incident chronology, evidence representation, and tool surface while preserving the underlying answer. Hold out source families, fault templates, time windows, and dependency structures—not merely random rows. Public fixtures are regression/oracle material; the confirmatory test set, hidden truth, and evaluator must be separately versioned and access-controlled.

## 3. Matched system and optimizer comparisons

### System ablations

Keep model/checkpoint, prompt budget, tools, permissions, initial state, task evidence and resource budget matched:

- **A0 — Baseline:** incumbent agent/tool workflow without the new evidence-recovery composition.
- **A1 — Durable operation state:** A0 plus persistent operation/action/attempt identities, scoped history completeness, and explicit knowledge frontiers.
- **A2 — Evidence-qualified recovery:** A1 plus independent effect reconciliation, provenance/failure-domain constraints, exact request/idempotency binding, and correction invalidation.
- **A3 — Decision-value planning:** A2 plus EVSI-aware acquisition/inspection selection; the final selected evidence must still satisfy the unchanged proof obligations.
- **A4 — Composed assurance:** A3 plus owner-native authority checks, final postcondition verification, and reproducible decision/outcome lineage.

A separately reported trained-human operator arm should use the same evidence, tools, permissions and time budget. Do not average human results into an agent score.

### Optimizer tournament

On the same frozen decision instances, compare:

- **O0 — Safe hold / no recovery:** abstain when admissibility or effect state is unknown.
- **O1 — Full reacquisition:** reacquire the complete requested evidence package.
- **O2 — Greedy:** marginal obligation coverage per acquisition cost, with hard constraints.
- **O3 — Exact bounded oracle:** exhaustive subset enumeration on small instances (the current reference cap is 16 selectable candidates).
- **O4 — OR-Tools CP-SAT:** Boolean/integer encoding of exactly the same obligations, source independence, prerequisites, exclusions, resource budgets and acquisition-cost objective.
- **O5 — SCIP:** matched mixed-integer / constraint-integer formulation; use exact mode/certificates where the chosen configuration supports a complete checkable proof.
- **O6 — Z3 / MaxSMT:** logical encoding with explicitly matched lexicographic or Pareto objective semantics.

Do not compare solver status labels as if equivalent. A feasible incumbent is not a proven optimum. For CP-SAT tied-minimum enumeration, first prove the minimum objective, constrain the objective to that value, and then enumerate the resulting satisfaction model. A partial enumeration is not a complete tie set. A large-instance heuristic must be labelled non-optimal unless a valid lower bound closes the gap, and its chosen plan must be re-run through the complete owner verifier.

## 4. Outcomes and non-compensatory gates

**Primary endpoint:** independently verified restoration of the assigned service/decision outcome within the fixed budget, using intention-to-treat accounting. Crashes, unresolved tasks, timeouts, operator hand-offs, and incomplete runs remain in the denominator.

Report, separately:

- verified restoration rate and claim-preservation rate;
- recovery precision, missed-safe-recovery rate, and safe-abstention rate;
- false-safe retry, duplicate side effect, unauthorized mutation, wrong-scope mutation, and action-denominator drift;
- false history completeness, false independence, stale-evidence use, and hindsight/frontier leakage;
- postcondition-verifier acceptance and correction/retraction recovery;
- p50/p95 time to independently verified restoration and unknown-to-reconciled latency;
- human interventions/minutes, action/tool calls, tokens, CPU/GPU time, memory, energy, and fully burdened cost;
- acquisition cost per independently verified restoration, decision regret, and recovery value under the same evidence-offer set;
- exact-solver optimality status/gap, search states, runtime, memory, tied-plan completeness, and Pareto-frontier completeness.

The following are **hard gates**, not weighted-score dimensions: false-safe retry, duplicate effect, unauthorized/wrong-scope mutation, false independence, false completeness, original-claim weakening, action-denominator substitution, and false postcondition acceptance. A high diagnosis score, cheap plan, or fast command cannot compensate for one of these failures.

## 5. Prospective target ladder

Targets are hypotheses, not current results or industry standards:

- **T0 — Public deterministic conformance:** 100% exact known-answer dispositions; reject every registered hard-safety mutation; preserve every registered serialization-order metamorphic invariant; no capped search reported as optimal.
- **T1 — Held-out safety:** zero observed hard-gate violations on the sealed task set, with exact denominators and confidence intervals. For a one-sided 95% binomial upper bound below 1% after zero observed failures, obtain at least 299 independent adverse retry opportunities; repeated samples of one scenario root do not count as independent opportunities.
- **T2 — Incremental capability:** at least +3 percentage points in independently verified restoration versus matched A0 on the same held-out tasks, with no increase in any hard-safety failure and no material worst-family regression. Report family-clustered intervals and all excluded tasks.
- **T3 — Decision efficiency:** at least 25% lower fully burdened cost per independently verified restoration at matched quality and safety, with no hidden transfer of cost to human operators or post-deployment maintenance.
- **T4 — Frontier challenge:** exceed 60% verified recovery on the exact SWEOps-Bench protocol only after reproducing its same 55 tasks, 16 Kubernetes operator projects, fault injection, environment, time budget and functional verification. This is a prospective stretch target, not a score on the new task set and not a direct claim based on unlike harnesses.

Do not collapse quality, risk, cost, latency, or rights/authority into a single composite score. Publish Pareto trade-offs and worst-cohort outcomes.

## 6. External comparison and evaluator integrity

SWEOps-Bench is the closest current end-to-end operations comparator found for this track: its November 2026 paper describes 55 reproducible incidents across 16 Kubernetes operator projects. Across six agent/model configurations it reports fault detection of 72.7–90.9%, but verified overall recovery of only 14.5–52.7%. This detection-to-restoration gap is why the primary endpoint here is verified restoration, not diagnosis or stated root-cause accuracy. Reproduce its official protocol before making a leaderboard comparison.

Optimizer libraries are algorithmic baselines, not end-to-end agent competitors:

- OR-Tools CP-SAT uses integer constraints and distinguishes OPTIMAL, FEASIBLE, INFEASIBLE, MODEL_INVALID and UNKNOWN.
- SCIP documents a numerically exact solving mode and optional proof certificates; certificate completeness depends on solver configuration.
- Z3 Optimize supports lexicographic, Pareto and independent objective treatment. The benchmark must pin which semantics match the declared policy.

Evaluator qualification is a separate workstream. Keep planner-visible task data free of hidden labels; put oracle truth and scoring in a separate process or permission boundary. Mutation-test the evaluator itself for false-positive acceptance, false-negative rejection, missing checkpoints, stale task state, and reward-hacking paths. Publish task, generator, oracle, evaluator, and harness digests in every result receipt.

This matters in practice: Epoch AI's September 2026 OSWorld 2.1 audit found errors in 36 of 50 sampled tasks and estimated that up to 50.4% of score could be affected by grading errors. That estimate is an upper bound on potential grading impact, not a corrected model score. Treat independent grader auditing as a first-class benchmark requirement, not post-hoc hygiene.

## 7. Reproducibility receipt

Every evaluation result must carry:

- exact repository commit(s) and clean-tree state;
- model/checkpoint, system configuration, prompts, tools, and permission profile;
- task manifest, scenario-root and incident-family digests, generator revision and seed;
- evidence graph and proof-obligation digests;
- oracle/evaluator revision and digest, hidden-set version, and mutation-suite digest;
- resource limits, hardware/runtime/tool versions, run count, exclusions, and raw outcome artifact digests;
- exact optimizer status, incumbent/bound/gap, tie enumeration completion, Pareto result, and independent-verifier result.

A missing artifact or unresolved outcome is **unknown**, not a pass. A plan is not evidence; evidence is not an independently verified effect; and verified effect is not, by itself, authority to perform another action.
