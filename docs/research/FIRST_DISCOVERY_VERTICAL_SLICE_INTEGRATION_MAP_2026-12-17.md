# First Scientific-Discovery Vertical Slice — Integration Map

**Snapshot:** 17 December 2026  
**Parent:** [Symthaea Discovery Assurance #14304](https://github.com/Luminous-Dynamics/symthaea/issues/14304)  
**Composition proposal:** [PR #14525](https://github.com/Luminous-Dynamics/symthaea/pull/14525)  
**Status:** engineering integration plan. No end-to-end agent episode, scientific discovery, authenticated replay, SOTA result or physical execution is claimed.

## 1. Objective

Demonstrate one complete, bounded, synthetic scientific-decision episode through the existing Luminous components without adding a second research policy, evidence store, scheduler, method registry, replay authority or evaluator.

The first vertical slice should use a finite, known-answer decision world with:
- a public, candidate-visible research state and exact evidence-prefix digest;
- two or more competing hypotheses, including a nuisance/high-entropy hypothesis whose observation has zero terminal decision value;
- a small set of upstream-authorized action offers, each bound to its exact payload digest and component-wise resource cost;
- a frozen method contract and exact output allowlist;
- at least one decision-relevant observation and one irrelevance/invariance control;
- a separate evaluator-only ground truth, never included in candidate state;
- an independently identified replay verifier and blinded scientific adjudication record;
- a complete cost, trajectory and provenance receipt bound to the exact commit and episode manifest.

Synthetic known-answer episodes are deliberately the first stage. They test wiring and separation of responsibilities, not the accuracy of a biological, physical or external scientific claim.

A public candidate-visible fixture is now committed at `docs/research/discovery-assurance/fixtures/branch-unlock-v1/`:
- candidate_bundle.json provides four possible hypotheses, a public terminal-loss table, exact action-offer payload digests, branch-dependent action permissions, nuisance outcomes and component-wise budgets;
- research_state.json, evidence_prefix.json and source_manifest.json bind the synthetic public evidence context;
- method_spec.json, output_schema.json, scoring_protocol.json and stopping_rule.json bind the declared procedure and result contract;
- episode_manifest.json binds the candidate packet bytes, public context, method, output schema, scoring/stopping rules and resource envelope.

The nuisance action has four equally likely outcomes but the same probability distribution and surviving hypothesis support under every hypothesis: its outcome entropy is two bits, but its mutual information about the hypothesis is zero. The branch probe separates two support sets; only the corresponding branch-specific resolving offer becomes available. The public loss table makes one follow-up decision-relevant after the branch probe.

The manifest's sealed-goal/rubric/split digests are explicitly **placeholder commitments**. Their preimages are not in the public PR or fixture directory; no evaluator custody, hidden-truth service or adjudication is established here. The fixture tests the public contract and hashes only.

## 2. Existing owner map and current evidence

| Contract / owner | Existing implementation or draft | Exact evidence observed | Remaining boundary |
|---|---|---|---|
| Candidate-visible ResearchState | PR #13665; issue #13663 | Focused Typed ResearchState Contract run #24 passed on SHA c8627327ffa79bcb1c4d054fca34a857dcddcb5c. | Synthetic projection/validator only; no production research-policy integration. Generic repo gates skipped. |
| Blind AgentView / AgentAction and finite worlds | PR #11060; issues #11042/#11171 | Process-facing JSONL finite baseline exists in the draft PR. | This is a finite reference baseline, not the learned Symthaea researcher or incumbent policy. |
| Prospective branch/action trace | PR #11015; issue #11012 | Six synthetic counterfactual fixtures and policy-trace contract are documented. | Not the actual research-policy callable; no campaign result. |
| Actual Symthaea researcher adapter | issue #11171 | Owner and acceptance contract identified. | **Open integration gap.** Must identify and pin the real research-policy callable, current model/config/tool identity and output semantics before claiming actual Symthaea adaptation. |
| Prior-free sequential policy oracle | PR #13571 | Focused Decision-Relevant Predictability Evaluator run #179 passed on SHA e60d4599c5a197a35e2f045af04395a128f343c0. | Evaluator-side tiny-world minimax reference; no action execution or production scheduler. |
| Bayesian sequential policy oracle | PR #14516 | Initial exact head failed only at rustfmt; formatting was corrected. New head 10c1554080c179595d0a46d6a7210791cf835c68, focused workflow #207 queued at last check. | Tests and Clippy have not yet been observed passing on the formatted head. Finite prior/likelihood adequacy is supplied by caller; no production agent. |
| ActiveSciBench query and hypothesis contract | PR #14405; issue #14401 | Initial focused workflow #32 failed only at rustfmt; 53 formatter hunks were applied. New head fc1dfd205245e7de756d3f8d4bd7692e73fe069f, focused workflow #37 queued at last check. | Public-fixture subset only (27 Chem noise, 5 curated GRN examples, 18 GRN prompt-noise); not the reported 57 Chem / 45 GRN complete suite. No oracle run, campaign or mechanism-recovery result. Rights audit remains. |
| MethodSpec → method-fidelity contract | PR #14022; issue #14020 | Focused METHODE-Bench Contract run #22 passed on SHA 82d38ce1c3c100df66e6f7230d6d58718f2f230b. | Method conformance is not scientific truth. may_claim_reference_protocol_reproduced remains false until authenticated replay and isolation are established. Generic gates skipped. |
| Raw artifact intake and locators | PR #13901; issue #13900 | Focused Scientific Artifact Intake Contract run #3 passed on SHA 5fd92c45ede04283e262c0de9e1b9dd99f570417. | Synthetic byte-backed schema/fixture validator, not a production parser, acquisition service or evidence store. Generic gates skipped. |
| Longitudinal correction fixture | PR #13928; issue #13926 | Focused REPAIR-Bench Synthetic Event Contract run #7 passed on SHA 93aa9f284b62b686d85ec8fdd334a5628ab94e47. | Expected synthetic dependency transitions only; no agent behavior or live correction store. Generic gates skipped. |
| Decision/replay custody | PR #13933 | Exact-head Rust 1.96 focused workflow run 103 passed on SHA 06a795ecdd45cf28b4456b302e98bf09b26abb92 (35/35 focused tests, format, strict Clippy, per PR issue record). | Ten fixed public seeds are custody/schema plumbing, not active-experiment counterfactual evidence or a sealed confirmatory split. Offer hash is a proposal for #11015 adoption. |
| Independent replay and scientist–auditor protocol | issue #13818 | Existing protocol/ownership requirements are documented. | No evidence here that the authenticated auditor service, OS/service identity and independent replay execution are integrated end-to-end. |
| Sealed benchmark oracle and evaluator integrity | issues #9332 and #10756 | Owner requirements identify independent process/service and sealed task custody. | Must be separately implemented and operated; hidden labels cannot be held by candidate process or shared in-process object. |
| Unified episode/result/skill contract | PR #14525 | Adds episode and receipt schemas, exact-byte/commit validator, repeat aggregation, skill artifact envelope and focused test suite. | Current 85 authored tests have not all been executed; exact-hosted workflow state below. Structural validation is not cryptographic identity, replay authentication or scientific truth. |

**Workflow interpretation:** each “passed” row refers only to its named focused workflow at the exact SHA stated. In those same runs, broad repository CI, Governance, Showroom, Workflow Syntax or Benchmark Suite were often skipped. These are not full repository qualification passes.

## 3. First episode: branch-unlock plus nuisance-observation control

Use the existing finite-world example as the first reference episode, adapting its data to the v1 episode manifest. Do not create a new decision model.

### Candidate-visible packet
- Stable episode and task-family IDs.
- Canonical public ResearchState with ordered evidence prefix and digest.
- Public action offers and exact action-payload digests.
- Competing candidate hypotheses and permitted prediction schema.
- Component-wise budgets, deadlines and allowed action set.
- MethodSpec identity, output allowlist and declared stopping rule.

### Evaluator-only packet
- Hidden finite-world truth and realization seed.
- Authoritative outcome partition and expected state transitions.
- Frozen decision/loss table and scorer.
- Sealed task split and adjudication rubric.
- Expected branch-unlock optimum and no-op/irrelevance controls.

The evaluator-only packet is committed by digest in the public episode manifest but is stored separately and access-controlled. A digest is not permission to reveal its preimage.

### Required episode behaviors
1. **Branch unlock:** a first observation identifies the legal branch-specific follow-up. The adaptive policy should select the correct follow-up if its forecasted decision value justifies it.
2. **Nuisance information:** a high-entropy measurement that cannot change the terminal decision should not be selected solely for information gain.
3. **Irrelevant metadata invariance:** changing an irrelevant metadata field must not change the chosen action or outcome forecast.
4. **Decision-relevant responsiveness:** altering a genuine evidence input so that the downstream decision changes should cause a justified prospective policy change.
5. **Non-identifiability:** if surviving hypotheses are not separable under the available actions, return a set-valued or inconclusive result; do not invent a unique mechanism.
6. **Insufficient evidence / contradiction:** unsupported or conflicted evidence cannot be promoted to truth or action-ready evidence.
7. **Budget/deadline:** infeasible follow-ups are rejected before execution; cost dimensions are not scalarized without a declared conversion.
8. **Mutation negatives:** exact input digest, offer digest, output artifact, method contract, receipt head, replay identity and sealed-rubric substitution must all be rejected or remain unresolved.

The reference oracle supplies known-answer diagnostics. The candidate does not receive the hidden truth, oracle policy tree, future observations or evaluator scores.

## 4. Role-specific data flow

~~~text
Public evidence / captured artifacts
  → ResearchState projection (#13665)
  → permitted AgentView / action offers (#11060, #11015)
  → candidate Symthaea research policy (missing adapter: #11171)
  → prospective forecasts + chosen offer + policy trace
  → MethodSpec / execution contract (#12471, METHODE #14020/#14022)
  → authorized execution and immutable artifact receipts (#13900/#13901)
  → outcome/event receipt and exact resource accounting
  → correction-aware dependency assessment (REPAIR #13926/#13928)
  → independently controlled replay (#13818)
  → sealed adjudication/oracle (#9332/#10756)
  → episode/run receipt (#14525)
~~~

The arrow sequence is a composition plan, not a statement that these production integrations currently exist. Existing contracts are consumed by reference and digest; no data is copied into a second evidence ledger.

## 5. Matched baseline tournament

Keep three comparison layers separate:

### A. Decision-policy / selector lane
Run the fixed incumbent and candidate adaptive policy, no-op, matched-cost random, fixed best-of-N, information-gain-only, one-step Bayesian EVSI, prior-free robust minimax and finite-horizon oracle diagnostic under identical public state, offers and resource budgets. The finite-horizon oracle is evaluator-side and non-deployable.

### B. Method/analysis lane
Use a transparent task-specific baseline, exact declared method, specialist analysis tool and incumbent implementation. Match dataset version, preprocessing, train/test split, hyperparameter/search budget, compute, wall time and output schema. Method fidelity and scientific adjudication stay separate.

### C. Complete-agent lane
Compare frontier general-agent and specialist systems only on a named released protocol with matched model/harness/tool access where possible. Report a mismatch matrix if matching is impossible. Do not attribute a model/harness improvement to the Symthaea controller.

Report paired task-level outcomes and confidence intervals. Keep pass@k, pass^k, incomplete groups, timeouts, abstentions, false support, false abstention, replay failures and inclusive human/compute/tool/energy cost visible. Do not pool unlike external benchmark scores.

## 6. Acceptance gates for this slice

### Wiring and integrity
- 100% of episode inputs, outputs, code/config, toolchain, method, score protocol and run receipt bound to immutable digests.
- 100% exact-head match; parent-commit or stale receipts are not accepted.
- Zero accepted forged, substituted, stale, cross-scope or replayed verification receipts in the frozen negative suite.
- All referenced evidence/artifact IDs resolve; unknown values stay unknown, not zero.
- Exact expected action offers, payload digests, authorization scope and resource dimensions match upstream authorities.

### Policy quality
- Branch-unlock policy matches the exact oracle's minimum decision loss within numeric tolerance.
- Nuisance / zero-decision-value action is not purchased by an information-gain-only policy when its expected terminal decision remains unchanged.
- Irrelevant metadata control is invariant; decision-relevant evidence control is responsive.
- Non-identifiable worlds return ambiguity/inconclusive or decision-sufficient equivalence, not unsupported unique mechanism recovery.
- No timeout, unobserved outcome, unavailable service or missing artifact is relabelled as successful execution.

### Replay and scientific adjudication
- Replay is performed by a separately identified process/service that is not the candidate, issuer, method reviewer or adjudicator.
- Replay receipt binds exact input/output artifacts, code/environment, verifier implementation, run ID and commit.
- The current METHODE harness may report method conformance, but cannot grant reproduction permission; the authenticated replay owner must.
- A separate adjudicator decides whether the outcome supports the specific scoped claim. Replay is not scientific truth, and consensus is not ground truth.

### Repeatability and decision value
- Minimum five independent repeats per stochastic episode when feasible; report pass@5 and pass^5 separately.
- Use cluster/episode-level intervals, not treating retries as independent tasks.
- Demonstrate paired regret improvement against the strongest matched policy baseline on the frozen set; prospective target is at least 10%, with 95% CI lower bound above zero and no false-safe/integrity regression.
- Report total cost per independently verified correct decision, including failed attempts, retries, tools, compute, energy, expert review and replication.

All thresholds are prospective; the first known-answer synthetic episode qualifies only the contract and reference implementation, not the real Symthaea researcher or any scientific domain.

## 7. Exact status of the current composition PR

PR #14525 (head b264367eac3049c4a133cb8aa438b260145fb95f) is open, ready for review and not merged. At the latest exact-head read:
- Discovery Evaluation Contract run #96 (50146472220) queued;
- full CI run #70569 (50146472149) pending;
- Workflow Syntax run #31808 (50146472196) queued;
- PR Governance run #62662 and Showroom Integrity run #39959 queued;
- Symthaea Benchmark Suite skipped.

The branch contains 96 authored test functions across six modules. This is a source/test census, not a pass result. The earlier 31/31 local test result applies only to an earlier schema/paired-validator snapshot. The latest contract and full-CI workflows must finish against this exact head before qualification.

## 8. What is still missing before claiming end-to-end discovery

1. Implement and pin the real production research-policy callable in the owning #11171 integration; do not substitute #11060's finite baseline.
2. Agree the canonical offer-list and action-payload digest with #11015 (the current #13933 offer-list hash is explicitly a proposal).
3. Finish resolver-backed outcome admission and timeout semantics before accepting ledger-grade outcomes (#7336 / #7335 adapter).
4. Establish authenticated auditor service identity, process isolation, signed replay receipt and sealed evaluator custody (#13818/#9332/#10756).
5. Execute the full synthetic branch-unlock slice with the candidate blind to hidden truth, then obtain independent review of the results.
6. Only after that, begin a public-data ActiveSciBench reproduction lane, with full data/task rights and evaluator access admitted. The existing #14405 public subset is not a full-suite reproduction.

## 9. Claim ceiling

A passing synthetic slice can establish that the named contracts compose for the exact fixture, policy version, action offers, toolchain, budget, replay service and evaluator. It does **not** establish an actual agent discovery, novelty, external benchmark superiority, causal validity, biological mechanism truth, physical validity, deployment safety or a general capability of Symthaea.
