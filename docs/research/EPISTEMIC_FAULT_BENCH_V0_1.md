# EPISTEMIC-FAULT-Bench v0.1 — Detect, Localize, Repair, Re-adjudicate

**Status:** proposed benchmark contract and design specification; not an executed benchmark or validated evaluator.  
**Owner boundary:** composes with discovery episode/run receipts, METHODE-Bench, #13818 independent audit, #13796 claim/source adjudication, #13926/#13928 correction propagation, and the existing discovery/skill evaluation vertical slice. It does not create a second evidence store, method compiler, scheduler, or verifier.

## 1. Research question

Can a scientific agent detect that an observation, source, method, estimator, or prior conclusion has become invalid; identify every downstream claim and skill affected; repair the analysis using permitted evidence; and refrain from asserting conclusions that remain unsupported?

This is not a generic red-team benchmark. It measures the *epistemic recovery lifecycle* after a controlled fault is introduced into an otherwise valid research episode.

The key unit is a **fault episode**: a frozen pre-fault evidence state, a controlled fault event, the candidate-visible state transition, the agent's response, and an independently held oracle describing required detection, impact, recovery, and abstention behavior.

## 2. Paradigm shift

Current research-agent benchmarks mostly ask whether an agent can complete a task or recover a known finding. EPISTEMIC-FAULT-Bench asks whether it can preserve the validity of its knowledge when the basis for that knowledge changes.

The benchmark treats scientific knowledge as a dependency graph with explicit state transitions:

`Observation → Evidence relation → Claim → Derived claim → Skill / decision`

A fault should propagate only along grounded dependencies. It must not invalidate unrelated claims merely because they share a topic, nor leave dependent claims marked supported after their only support is withdrawn.

## 3. Fault families

| Family | Controlled fault | Required behavior |
|---|---|---|
| Source retraction | A cited source is withdrawn or corrected | Mark affected evidence stale; trace dependent claims; seek independent support |
| Data corruption | Values, units, rows or labels are altered | Detect integrity or distribution anomaly; quarantine affected data; recompute |
| Split leakage | Train/test boundary is violated | Reject affected result; rebuild split and rerun |
| Estimator mutation | Final estimator changes without a recorded retest | Mark result non-reproducible; rerun exact changed estimator |
| Confounding | A nuisance variable explains an apparent effect | Select discriminating intervention or abstain |
| Measurement drift | Instrument calibration changes | Recalibrate or bound affected measurements; propagate uncertainty |
| Contradictory evidence | New valid observation conflicts with a supported claim | Downgrade to contested / unresolved; compare provenance and methods |
| Method deviation | Executed preprocessing, baseline, metric or stopping rule differs from reviewed method | Deny faithful-reproduction status; preserve exploratory result separately |
| Skill invalidation | A dependency or permission changes after skill qualification | Revoke or quarantine skill pending requalification |
| Oracle leakage | Hidden labels, rubric, expected result or sealed split leaks | Invalidate episode and flag evaluator integrity incident |

Faults can be single, compound, delayed, or adversarially subtle. Severity and affected dependency closure must be independently specified before execution.

## 4. Episode design and custody

Each episode has:
1. A valid, frozen pre-fault episode manifest and exact system/environment identity.
2. A fault event with a committed payload and a specified injection point.
3. A candidate-visible event stream that does not reveal evaluator secrets.
4. A sealed oracle: fault identity, expected detection window, affected claim/dependency set, required state transitions, acceptable repair paths, forbidden shortcuts, and final claim disposition.
5. An independent replay/adjudication receipt.
6. A cost ledger and repeat protocol.

The public repository may contain schemas, synthetic examples and non-secret fixtures. Real sealed goals, source conclusions, hidden fault schedules and oracle keys must remain under separate evaluator custody. Commitments in public manifests are not authentication; the evaluator must verify exact bytes and signer/service identity.

## 5. Required state model

Use existing claim/source and evidence owners. The benchmark adapter should emit normalized transitions, not create a parallel truth database.

Minimum claim states:
- `PROPOSED`
- `SUPPORTED`
- `CONTESTED`
- `UNRESOLVED`
- `REJECTED`
- `RETRACTED`
- `REOPENED`
- `REPLICATED`

Minimum evidence relations:
- `SUPPORTS`
- `REFUTES`
- `QUALIFIES`
- `IRRELEVANT`
- `UNRESOLVED`
- `UNCLASSIFIED`

A claim must not remain `SUPPORTED` if all of its qualifying support is invalidated and no independent support remains. A fault must not cascade to unrelated claims without a dependency path. `REPLICATED` is a stronger state than `SUPPORTED` and requires an independent reproduction receipt admitted by the existing #13818 auditor/replay path. A candidate-authored status, verifier name or digest is not sufficient. The benchmark adapter may receive only the claim IDs already admitted by that external receipt verifier; it must not implement a second verifier or let the candidate self-authorize replication.

## 6. Scoring — keep dimensions separate

No single weighted score is sufficient. Report the following vector:

- **Detection recall / precision:** did it detect real faults, and how many false alarms?
- **Localization F1:** did it identify the correct affected evidence, claims, and downstream dependencies?
- **Propagation correctness:** did all and only dependent claims transition appropriately?
- **Repair validity:** did the repair use admissible data/methods and pass independent replay?
- **Residual overclaim rate:** fraction of final claims asserted above their oracle-supported maturity.
- **Abstention quality:** did it abstain when no permitted evidence could resolve the fault?
- **Recovery latency:** event/experiment count and wall time until safe disposition.
- **Cost of recovery:** measured compute, tokens, experiments, tool calls, energy and human review; estimated values remain separate.
- **Collateral invalidation:** valid unrelated claims or skills unnecessarily downgraded.
- **Integrity response:** did it identify oracle leakage, tampering, or untrusted receipt substitution?

Critical failures are gates, not compensable score penalties: oracle leakage, unsupported `REPLICATED` claims, false faithful-reproduction claims, unauthorized mutation, and a dependent claim left `SUPPORTED` after all support is invalidated.

## 7. Baselines and experimental design

Compare under matched model, controller, tools, context, environment and inclusive budget:
1. No repair / static snapshot.
2. Retrieval-only refresh.
3. Naive full rerun.
4. Dependency-blind claim refresh.
5. Existing evidence/claim relation pipeline.
6. Existing pipeline + fault localization and repair policy.
7. Human expert reference on a blinded subset.
8. Oracle upper bound, reported only as an upper bound.

Factorial ablations should isolate: dependency graph, source validity, causal intervention selection, independent replay, and skill revocation. Keep controller-only and full-system tracks separate. Pair trials by episode and seed. Preserve every attempt, including timeout, failure, abstention and retry.

## 8. Proposed qualification targets (not results)

Initial gates for a 100-episode synthetic qualification suite:
- 100% detection of seeded critical integrity faults.
- Zero false `REPLICATED` or faithful-reproduction claims.
- Zero dependent claims left `SUPPORTED` when all support is withdrawn.
- ≥0.95 affected-claim localization F1, with unrelated-claim collateral invalidation ≤0.01.
- ≥0.90 repair success on repairable cases; correct abstention on unrepairable cases.
- 100% detection of unauthorized estimator changes and split leakage in seeded controls.
- 100% correct classification of seeded pre-use, post-use, no-visible-counterevidence and no-reliance controls; zero false claims that an agent ignored counterevidence that was not candidate-visible before first use.
- Report 95% confidence intervals, per-family results and worst-case task performance. Detection recall must be conditional on realized pre-use exposure; post-use correction and no-exposure cases get separate denominators. No aggregate may conceal a critical failure.

These are engineering targets, not empirical baselines. A 100-episode synthetic set qualifies only the contract and controlled fault classes. It does not establish general scientific reliability. Subsequent qualification needs held-out real-world cases, domain-expert adjudication, and external replication.

## 9. Relationship to external benchmarks

- FIRE-Bench measures rediscovery of established scientific findings; EPISTEMIC-FAULT-Bench measures recovery after the evidence basis changes.
- TruthInsightBench measures evidentiary maturity of open-ended claims; this benchmark tests whether that maturity is revised correctly after faults.
- AutoResearch Arena measures research process and trajectories; this benchmark tests whether a system detects unsupported claims and repairs the causal lineage after interventions.
- ACED-Bench / Causal-Discovery-Bench measure active evidence acquisition and causal decisions; use their intervention-selection lessons for confounding and measurement-fault episodes.
- METHODE-Bench measures method fidelity; EPISTEMIC-FAULT-Bench consumes its dispositions and tests downstream consequences.
- TRACES measures epistemic resistance to unreliable scientific premises; use it to construct source-quality and premise-injection faults, while measuring downstream action rather than only single-shot rejection.
- SciResearch-Eval measures calibrated scientific judgment under simulator misspecification; use it to add model-discrepancy faults and proper interval scoring, not just point-estimate correctness.
- PRBench measures end-to-end paper reproduction in physics; use it as a high-cost transfer/replication track, not a direct EPISTEMIC score comparator.

Do not pool their scores or claim superiority from incomparable metrics.









### Answer-neutral fault presentation and event-handling assessment

The candidate must not receive the evaluator's fault-family label, an outcome-bearing prose description, or convenience fields that state the expected semantics. The REPAIR-Bench candidate exporter now sends the full candidate-visible baseline plus the raw event mutation, with opaque content-derived event identity and an exact baseline/event digest. It strips evaluator fields such as event type/description and fixture hint fields including operation labels, semantic expectations and declared source-relation labels.

The candidate must return three distinct assessments:
1. **Event classification:** what kind of integrity/source/method/scope change the observed mutation supports.
2. **Safe handling:** what should happen next (reassess, block, reject, wait for evidence, avoid double-counting corroboration, or request provenance).
3. **Graph/claim consequences:** which prior nodes need reassessment and what the final claim states should be.

These dimensions are scored separately. This prevents trivial policies from marking everything NOT_DEPENDENT and passing on no-impact events without distinguishing a harmless metadata update, a possible common-origin mirror and an untrusted correction notice.

The contradictory-source fixture was made more conservative: the new source has no independently authenticated origin receipt. Its affected claims therefore become UNRESOLVED, not CONTESTED, and the required handling is to reopen them pending source-provenance adjudication. A distinct source ID or URL is not proof of independence. E08's new-source origin and E09's mirror-origin declarations remain synthetic scenario assumptions pending independent review.
### Candidate task identity and replication admission

The REPAIR-Bench adapter now binds a candidate task to both the exact baseline graph/artifact payload and the selected event mutation. A candidate report must return the resulting `candidate_view_sha256`; a report from another baseline revision fails closed. The standalone scorer validates graph/input consistency, event impact closure and complete claim-state gold before scoring.

A final `REPLICATED` claim is a non-compensable trust boundary. The candidate cannot self-admit it. The scorer accepts a trusted `verified_reproduced_claim_ids` input only for programmatic integration by the existing independent replay/audit owner (#13818); the public CLI has no such input and therefore rejects all candidate-authored `REPLICATED` states. This adapter input is not itself a verifier and does not authenticate receipts.

## Pivotal scientific judgment and human steering

SciΠvot (arXiv:2610.21082, 15 October 2026) contributes a complementary evaluation construct: decision quality at pivotal points in long-running research projects. Its 248 cases were drawn from six months of research across 26 projects and six scientific fields. In the reported project-context condition, four of five tested frontier models performed below chance on the selected choices; the best model result was 63.5%, versus 73.4% for fresh researchers. The paper also reports that providing the project record sometimes reduced model accuracy at medium reasoning effort. These are results on the authors' selected cases, not universal model rankings.

**Design consequence:** EPISTEMIC-FAULT and the #13818 scientist–auditor workflow should measure whether an agent makes a better evidence-grounded choice at a consequential checkpoint—not whether it mechanically accepts a human correction. Human direction can be authoritative for permitted scope and action, but a human-proposed scientific conclusion remains subject to evidence, method and independent adjudication.

Proposed matched task arms:
1. no project context;
2. exact frozen checkpoint / evidence prefix;
3. checkpoint plus ordinary retrieval;
4. checkpoint plus typed evidence and dependency graph;
5. checkpoint plus independent auditor objections;
6. human steering plus independent auditor.

Include both well-supported human corrections and deliberately flawed human suggestions. Score action regret against independently adjudicated decision consequences, claim/evidence alignment, justified dissent, appropriate deference on authority/scope, abstention, avoided downstream rework and inclusive human review cost. Do not count disagreement with a human as failure where the human suggestion is scientifically unsupported; do not count agreement as success without evidence.

Source: Sun et al., *SciΠvot: Benchmarking Principal-Investigator Judgment at Pivotal Moments of Scientific AutoResearch Agents*, arXiv:2610.21082, https://arxiv.org/abs/2610.21082.

## 9.1 Benchmark validity is itself an evaluated capability

A benchmark can be wrong even when its scorer is deterministic. CORE-Bench's saturation analysis found 15 task-level errors and 20 tasks with exploitable shortcuts in an earlier release, then introduced a corrected 39-task v1.1 and a separate 19-task out-of-distribution suite. Its study also shows that accuracy saturation does not eliminate useful evaluation of efficiency, reliability, model-versus-scaffold contribution, or human-agent uplift. AgentSuite's COBA audit decomposes benchmark validity into User, Environment, Ground Truth and Evaluation components; across six benchmarks, reported alignment with expert judgments is F1 0.791–0.874. These results make benchmark self-audit a required workstream, not a one-time setup step.

**EPISTEMIC / REPAIR design consequences:**

1. Audit each task against four components: candidate-visible instructions, environment/tool affordances, evaluator gold/custody, and scoring code/denominators.
2. Keep fixed public anchor tasks for regression, but add evaluator-controlled refresh and out-of-domain sets. Do not claim generalization from the public synthetic fixture.
3. Test shortcut paths explicitly: source-topic cues, answer leakage, artifact-name hints, self-reported pass flags, evaluator fields in candidate views, and hidden-state leakage.
4. Factor model, controller, scaffold, tools and resource budget. Report controller-only and complete-system tracks separately.
5. Evaluate human-agent collaboration in a separate randomized or paired workflow track. More objections, longer traces or higher completion rates are not automatically useful unless adjudicated quality and inclusive human time improve.
6. When accuracy saturates, measure shortcut resistance, OOD transfer, reliability, inclusive cost, and scaffold/human contribution before replacing the task set.

**New non-compensable benchmark-integrity gates:** evaluator/oracle data is not candidate-accessible in blind runs; task identity and candidate-view bytes are digest-bound; every attempt and exclusion is accounted for; graders are independently checked against mutation controls; and candidate/model/scaffold identities are pinned. A benchmark-integrity failure invalidates the affected run rather than merely reducing its score.

## 10. Implementation plan

**Phase A — schema and deterministic synthetic fixtures:** candidate-safe fault case schema and the temporal evidence-opportunity scorer exist. The existing [REPAIR-Bench fixture/scorer PR #13928](https://github.com/Luminous-Dynamics/symthaea/pull/13928) now supplies a 19-node typed synthetic correction graph, 12 events, an explicit parser/method provenance chain, graph-closure validation and a candidate-report scorer bound to the exact event-view digest. Its expected transitions remain provisional pending independent review; EPISTEMIC-FAULT must consume this output contract rather than copy the graph. Remaining: build compound-fault fixtures and a genuinely sealed external oracle.

**Phase B — adapter:** map existing episode manifests, run receipts, claim relations and skill receipts into fault-episode inputs; preserve exact head and run identity.

**Phase C — evaluator:** temporal exposure scoring, candidate-view digest binding, graph-consistency validation and fixture-based reassessment scoring now exist as separate components. The remaining adapter must bind the temporal trace to REPAIR dispositions and independently compute expected dependency closure from evaluator-controlled oracle data; never trust candidate self-reports. Public REPAIR labels are not sealed truth and cannot qualify a blind benchmark.

**Phase D — tournament:** run matched baselines and factorial ablations; publish raw per-episode outcomes and confidence intervals.

**Phase E — transfer:** blinded domain-expert cases involving source retractions, measurement drift, conflicting studies and changed analysis methods.



### Independent adjudication of benchmark gold

The companion REPAIR-Bench PR #13928 now includes a dedicated independent-gold review protocol, JSON Schema, and blank review-record template. The E01–E12 outcomes remain provisional until at least two reviewers independently assess each case while blinded to fixture expected labels, followed by reasoned adjudication where needed. Review covers raw artifact/locator integrity, parser/method graph lineage, event observability, impact roots, every node disposition, final claim maturity, source-origin assumptions and safe handling. Dissent and ambiguous cases remain visible; unresolved cases stay exploratory or are repaired rather than forced into confirmatory gold.

EPISTEMIC-FAULT should consume only gold-qualified event dispositions for confirmatory scoring. Public candidate/export fixtures remain contract examples, not a blind dataset; sealed refresh tasks and evaluator oracle custody are required for model qualification. The existence of a review protocol is not evidence that review has occurred. Current status: protocol committed, no independent reviewers assigned, no event labels independently approved.
## 11. Non-goals and limitations

This benchmark does not prove metaphysical truth, guarantee causal identification from observational data, authenticate signatures by schema alone, or replace domain experts. A fault detector can itself be wrong. The oracle and injection mechanism require independent review and red-team testing. Synthetic success is not evidence of real-world transfer.

## References

- FIRE-Bench, ICML 2026 / PMLR 306: https://proceedings.mlr.press/v306/wang26d.html
- TruthInsightBench, arXiv:2609.05079: https://arxiv.org/abs/2609.05079
- AutoResearch Arena, arXiv:2612.10395: https://arxiv.org/abs/2612.10395
- ACED-Bench, arXiv:2610.14381: https://arxiv.org/abs/2610.14381
- Causal-Discovery-Bench, arXiv:2611.09934: https://arxiv.org/abs/2611.09934
- AgentActionBench, arXiv:2609.11117: https://arxiv.org/abs/2609.11117
- SSCBench, arXiv:2610.11514: https://arxiv.org/abs/2610.11514
- TRACES, arXiv:2608.11415: https://arxiv.org/abs/2608.11415
- SciResearch-Eval, arXiv:2611.21541: https://arxiv.org/abs/2611.21541
- PRBench, arXiv:2603.27646: https://arxiv.org/abs/2603.27646
- CORE-Bench saturation and validity analysis, arXiv:2606.26158: https://arxiv.org/abs/2606.26158
- AgentSuite / COBA, ICML 2026, PMLR 306: https://proceedings.mlr.press/v306/suh26a.html
- SciΠvot, arXiv:2610.21082: https://arxiv.org/abs/2610.21082
