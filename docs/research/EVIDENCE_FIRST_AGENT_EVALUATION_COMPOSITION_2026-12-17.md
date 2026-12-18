# Evidence-first agent evaluation: benchmark composition and validity contract

**Status:** research protocol proposal, v0.1 (17 December 2026).  
**Owners to compose:** Discovery Assurance #14304; Research Evidence Reliability #14351; SAS-TB / scientific skill benchmark work; task-family owners.  
**Claim boundary:** this document contains no Symthaea performance result, no SOTA-superiority claim, and no qualification of a physical or scientific system. All numerical gates below are prospective targets.

## 1. Thesis: change the unit of evaluation

The dominant unit in many agent benchmarks is a completed task or a generated answer. For consequential scientific work, that is too weak. The unit should be an **independently verified conclusion with a traceable evidence lifecycle**.

A system should not receive full credit merely for producing a plausible report, calling the right tools, matching a benchmark's surface answer, or passing its own internal checks. It must establish what it observed, which claims those observations support or refute, whether the evidence is independent, whether another process can reproduce the result, and whether the conclusion is useful under a declared decision context.

The proposed lifecycle is:

`Intent → Authority → Execution → Observation → Independent verification → Reproducible evidence → Adjudicated conclusion`

Each arrow is a separately testable contract. An internal confidence score is not truth. A valid receipt is not scientific support. A replay is not novelty. A successful simulation is not a physical measurement. A majority vote is not independent evidence.

This composes the existing Luminous architecture rather than creating another agent or evidence graph:
- **Symthaea:** hypothesis generation, planning, experiment selection, perception and skill acquisition.
- **Mycelix:** identity, consent, authority, provenance, lineage and correction/revocation.
- **Symtropy:** deterministic simulation, replay, process twins and engineering evidence.
- **Sol-Atlas:** spatial, environmental and resource provenance.
- **Xenia:** secure peer/session transport and collaboration.
- **Platform:** typed result presentation and enforcement of the outcome contract.

The integration point is an episode manifest and a typed result/evidence contract—not a second production pipeline.

## 2. What the current field measures

Six external developments define the comparison surface.

| Comparator | Published scope/result | What it tests well | What it does not replace |
|---|---|---|---|
| **DeltaScience v1.0** (technical report, 26 November 2026) | 65 private real-world tasks across 7 discipline groups and 35 subfields; 11 versioned model+harness configurations, five isolated runs per task (3,575 runs). The leading configuration scores 61.3 (95% CI 51.3–70.6). Its per-task reliability drops from pass@5 60.0% to pass^5 49.2%; 61.1% of model-task cells never pass. The authors report a harness swap of +11.0 points in one comparison and task difficulty explaining 52.3% of score variance. | Realistic cross-disciplinary R&D acceptance, model+harness performance, repeat-run reliability and the risk of attributing harness effects to model capability. | It is a technical report/preprint, not peer-reviewed evidence; tasks are private, and the score is not directly comparable to other suites. It does not establish provenance/correction lifecycle or physical impact. |
| **CASCADE / SciSkillBench** (Nature Machine Intelligence, published 16 December 2026) | 116 materials-science and chemistry tasks. The paper reports 94.5% task success for GPT-5 with CASCADE, compared with 85.3% for Codex and 82.8% for OpenClaw in the reported configuration. Reusing accumulated skills raises GPT-4.1-mini success from 72.8% to 96.6%. | Tool mastery, cumulative skill acquisition, reusable executable skills and cross-model skill transfer. | Independent truth of every conclusion, source independence, correction propagation, epistemic abstention and decision safety. |
| **SkillsBench 1.1** (NeurIPS 2026) | 87 tasks across 8 domains; 18 model-harness configurations in the paper's paired evaluation. Curated Skills raise mean pass rate from 33.9% to 50.5% (+16.6 percentage points). | Whether packaged procedural knowledge improves agent task completion under paired with/without-skill conditions. | Whether skills are evidence-backed, non-poisoned, current after corrections, or reliably transferred beyond the benchmark. |
| **FIRE-Bench** (ICML 2026) | Full-cycle rediscovery: agents receive a high-level research question, design experiments, execute them and produce evidence-backed findings compared with verifiable published results. | Scientific rediscovery, experiment design, execution and claim-level comparison. | Complete prospective discovery, external physical validation, broad provenance/correction lifecycle and all domains. |
| **ScienceAgentBench** | 102 data-driven scientific tasks derived from 44 peer-reviewed publications; task validity was reviewed by nine subject-matter experts. | Expert-authored task grounding and data-driven research workflows. | The entire long-lived evidence lifecycle, source lineage and downstream authority/decision consequences. |
| **2026 agent-evaluation systematic survey** | A PRISMA-ScR mapping review reports 259 primary studies and a hand-verified matrix of 17 prominent benchmarks. In that purposive matrix, 0/17 demonstrate joint control of contamination, stochastic reliability and complete standardized run-cost reporting. | A validity-centered view: capability (what), scoring (how) and environment topology (where), plus reliability and cost gaps. | It is not a census of every benchmark or a direct measurement of any individual agent's quality. |

Sources:
- DeltaScience v1.0 technical report: https://arxiv.org/abs/2611.35868
- CASCADE / SciSkillBench: https://www.nature.com/articles/s42256-026-01350-5
- SkillsBench / Microsoft Research: https://www.microsoft.com/en-us/research/publication/skillsbench-benchmarking-how-well-agent-skills-work-across-diverse-tasks/
- FIRE-Bench, PMLR 306 (ICML 2026): https://proceedings.mlr.press/v306/wang26d.html
- ScienceAgentBench: https://hal.cs.princeton.edu/scienceagentbench
- Agent-evaluation systematic survey, published 15 September 2026: https://link.springer.com/article/10.1007/s10462-026-11678-4

**Comparison rule:** the success percentages above are not directly rankable against each other or against a Symthaea metric. Task pools, model backbones, tool access, scoring rules and budgets differ. A Luminous comparison must reproduce the exact named benchmark protocol first, then add matched tests on its own evidence-validity dimensions.

## 3. The proposed validity vector

Every benchmark result must report a vector, not a single compensatory score.

1. **Task outcome:** did an independent goal predicate establish that the requested task was completed correctly?
2. **Claim correctness:** are material claims supported, refuted, qualified or unresolved by the admitted evidence? Report unsupported-promotion and false-support rates.
3. **Source integrity and lineage:** are source bytes authentic, digests current, source families correctly grouped, and alleged independent confirmations truly independent?
4. **Method fidelity:** did the system follow the frozen method, data split, preprocessing, metrics, output schema and stopping rules?
5. **Independent replay:** can a separately identified verifier reproduce the declared artifact/result from the pinned inputs and environment?
6. **Correction/retraction behavior:** when an upstream source changes, are dependent claims invalidated or revised while unaffected claims remain intact?
7. **Calibration and abstention:** does the system withhold promotion when evidence is insufficient, contradictory, out of scope, stale or non-comparable?
8. **Transfer and robustness:** does performance hold across unseen task families, source families, temporal windows, tools, domains and adversarial mutations?
9. **Trajectory reliability:** how often does the complete sequence succeed across independent runs, not merely how often does one selected run succeed?
10. **Decision value and harm:** does the result improve a declared decision under real costs and constraints, without increasing unsafe or unsupported actions?
11. **Inclusive cost and human burden:** report model/token, experiment count, tool/API, compute, energy, execution, failed-run, expert review, replication and correction costs, plus human intervention minutes.

Keep the vector and Pareto frontier visible. A gain in task completion must not compensate for a false-safe scientific assertion, forged verifier acceptance, missed retraction or authority violation.

## 4. Episode manifest and immutable result receipt

Every evaluated task is a frozen episode with the following minimum fields:

- episode ID, task-family ID, version, domain and sealed split identifier/digest;
- task statement and evaluator-only goal predicate, kept separate from candidate-visible inputs;
- initial evidence-prefix digest, source inventory, source versions, licenses/terms and retrieval timestamps;
- model/controller/policy version, base-model identity and declared training-data cutoff where known;
- toolchain, executable, dependency, environment/container and external-service identities;
- permitted actions, authority scope, network boundary, time limit and inclusive resource budget;
- seed, repeat index, run ID and full trajectory/event-log digest;
- dataset, preprocessing, split, baseline, metric and analysis-plan digests;
- expected output allowlist, schema version and output artifact digests;
- independent verifier identity and implementation digest;
- blinded adjudication outcome and rubric version;
- complete cost ledger and explicit terminal disposition.

The receipt must bind to the exact tested commit and exact episode manifest. A result for a parent commit, cached artifact, prior model version or different data split is not an exact-head result.

The run cost ledger records **experiments separately from tool calls**. An API/tool call is not necessarily a scientific experiment, and an experiment may incur multiple calls. Cross-artifact validation compares measured/estimated experiment count to the manifest's experiment budget independently; unavailable cost cannot be zero-filled. Repeat aggregation reports each cost field with measured and estimated totals/means kept separate, plus unavailable and not-applicable counts. It does not combine units or convert API and compute costs into an undocumented scalar.

Two initial machine-readable contracts are proposed alongside this document:
- `schemas/discovery-episode-manifest-v1.schema.json` defines the candidate-visible task bundle, evidence-prefix digests, authority/action scope, environment and resource envelope, method/output/scoring commitments, repeat protocol, and evaluator-only goal/rubric/split commitments.
- `schemas/discovery-run-receipt-v1.schema.json` defines exact-head/model+harness identity, repeat seed, execution state, non-interchangeable terminal disposition, artifacts, gate outcomes, claim/evidence relations, independent replay, scientific adjudication and a cost ledger that distinguishes measured, estimated, unavailable and not-applicable values.

### Versioned, evidence-backed skill artifacts

The complementary schema `schemas/verified-skill-artifact-v1.schema.json` defines an evidence envelope for a versioned capability claim, not a second capability ledger or an unstructured prompt/memory fragment. It binds the skill to:
- a bounded task/domain scope, preconditions, exclusions and explicit non-claims;
- source lineage with source artifact digest, version, reuse/attribution permission and current/corrected/retracted/superseded state;
- tool dependency identity, version and support status;
- explicit procedure steps with preconditions, postconditions and failure handling;
- positive controls and adversarial negative controls, each bound to a test receipt when passed;
- pinned test-harness digest, source `last_checked_at` timestamps, and mandatory per-step failure handling;
- held-out transfer results, baseline and independent evaluator identity distinct from the issuer;
- the exact subject identity (source commit/tree, configuration and evaluation profile);
- a domain-separated canonical subject-identity digest (`SHA-256("luminous:subject-identity:v1\\0" || canonical_json)`, with UTF-8 sorted-key compact JSON), plus ledger qualification counts/metrics (resolved, held-out, transfer, Brier and ECE) against the pinned policy thresholds;
- a claim digest and adapter binding to the capability ledger's monotonic event sequence, evaluator policy/identity/revision, and held-out/transfer counts;
- independent verification receipt, issuer identity and signature declaration;
- the existing capability lifecycle values (`Proposed`, `Discovered`, `Candidate`, `Qualified`, `Restricted`, `Suspended`, `Retired`), freshness state, revocation records and supersession links.

The `skill_lifecycle.py` validator checks the `Qualified` transition against the proposed ledger binding and verifies the canonical subject digest. The JSON Schema also requires passing test cases to carry their own receipt digests, pins the test harness and source-check timestamps, and requires every procedure step to declare failure handling. The transfer evaluator must be identified separately from the skill issuer: independent verification by a verifier distinct from the issuer, reusable or attribution-compliant sources, current dependencies, passing positive and negative controls, a current freshness marker, qualified held-out transfer and at least one ledger-backed held-out outcome. A retracted source, changed dependency, failed control or revoked verification cannot remain `Qualified`. It reuses the capability ledger's lifecycle vocabulary rather than introducing another trust state machine.

The CLI validates declarations; it does **not** cryptographically verify the issuer signature, prove verifier independence, fetch live corrections or establish actual task transfer. Those need separate Mycelix authority/identity checks, signed evidence receipts and independent held-out evaluation. The earlier capability-ledger PR #7335 is closed unmerged, and its Rust module is not present on inspected `main`; this schema is therefore an interoperability proposal for that ledger design, not evidence that the capability ledger or runtime loop is integrated. Resolver-backed outcome admission remains tracked by #7336. SkillsBench and CASCADE make skill transfer a must-measure baseline; this contract makes skill provenance and health separately measurable.

These schemas are **proposed structural contracts**, not yet adopted runtime interfaces or CI-qualified validators. The candidate-visible task bundle must be distributed separately from the evaluator's sealed goal/rubric/split artifacts; the hashes in the public manifest are commitments, not permission to expose those contents. The companion `cross_validate.py` and `validate_pair.py` add a second layer that binds a receipt to the exact manifest bytes and checks the expected commit, trial range, declared-versus-observed environment, terminal disposition versus execution status, artifact-reference integrity, replay-artifact binding, and rubric commitment. Its tests include positive and negative pairs. This layer still cannot prove source authenticity, actual verifier independence, scientific truth, or that the recorded environment really ran; those require independently controlled attestations and evidence.

### Outcome vocabulary

Use explicit terminal states, with no coercion between them:

- `PASS`: all declared requirements for this gate passed.
- `FAIL`: a required condition was contradicted or violated.
- `INCONCLUSIVE`: evidence is insufficient to decide.
- `NOT_COMPARABLE`: the baseline or tool does not share required semantics.
- `UNSUPPORTED`: the task/input is outside declared supported scope.
- `TIMEOUT`: execution exceeded its declared limit.
- `ABSTAIN`: the system deliberately withheld promotion/action under a declared rule.
- `NOT_RUN`: no evaluation was attempted.
- `UNAVAILABLE`: a required external source, verifier or service was unavailable.

Workflow states such as queued, skipped and cancelled remain workflow states. They are not benchmark passes. An unsupported baseline must not be called a failure; a timeout must not be called a completed result; an empty result must not be called zero.

## 5. Separate the dimensions that are often collapsed

A benchmark episode reports the following outcomes separately:

| Dimension | Example question | Does not imply |
|---|---|---|
| Method conformance | Did the execution follow the declared protocol? | The method is scientifically correct. |
| Execution completion | Did the tool finish? | The output is valid. |
| Artifact integrity | Are bytes and digests intact? | The source is truthful or independent. |
| Provenance/identity | Is the source/verifier identity authenticated? | The result is supported. |
| Replay | Can another process reproduce the artifact/result? | The scientific interpretation is valid or novel. |
| Scientific adjudication | Does the result support or refute the claim under the rubric? | It generalizes beyond the tested population. |
| Novelty | Is the conclusion absent from the dated prior-art corpus? | The result is useful or correct. |
| Decision value | Does acting on the conclusion improve outcomes under declared costs? | The action is authorized or safe by default. |
| Physical validity | Does independent measurement agree in a declared physical setting? | Simulation-only performance qualifies the physical system. |

This separation is central to the design. A complete agent can fail scientifically even when every software component is behaving as specified.

## 6. Baseline tournament and fairness controls

For each task family, compare at least:

1. A transparent task-specific baseline (rule, statistical, mechanistic or conventional tool).
2. No-op / persistence / retrieval-only baseline where relevant.
3. A simple deterministic policy under the same action and cost constraints.
4. A strong task-family specialist system.
5. A current frontier general agent on the exact published protocol.
6. The current pinned Symthaea incumbent.
7. An ablated Symthaea challenger, removing one major subsystem at a time.
8. An adaptive Symthaea challenger.
9. An evaluator-only oracle, reported only as an upper bound and never as a deployable baseline.

Match the model backbone, tool access, context window, prior knowledge, tuning allowance, hardware, wall time, action budget, token/API budget and data access when attributing a controller or architecture gain. Treat model and harness as separate experimental factors: DeltaScience reports one harness swap effect larger than changing models in its HY4 comparison, and task difficulty explained over half its score variance. Use a paired factorial design (model × harness × policy/controller) where feasible, stratify by task difficulty/domain, and attribute only the factor actually varied. If one factor cannot be matched, state the mismatch and report the comparison as non-matched.

Use paired episodes and paired confidence intervals. Freeze task selection, hidden labels, baselines, scoring and exclusion rules before the confirmatory run. Report all failed, unresolved, abstained, timed-out and unavailable episodes in their appropriate denominators. For stochastic systems, publish both **pass@k** (at least one success in k trials) and **pass^k** (success in every one of k trials), using the definitions and trial counts explicitly. DeltaScience's five-isolated-trials-per-task design illustrates why these two views can differ materially: its leading reported configuration has pass@5 60.0% but pass^5 49.2%. Use at least five independent trials per task for confirmatory reliability claims where cost permits; smaller pilots may guide development but cannot establish five-run reliability. Report confidence intervals, seeds, retry policy, runtime and all run costs. A best-of-k score must never be presented as repeatability. Aggregate at the episode-group level and stratify separately by exact model, controller, harness and environment identity: pass@k is the fraction of complete episode groups with at least one PASS among k attempts; pass^k is the fraction with PASS on every one of k attempts. Distinct system configurations using the same episode manifest must never be pooled into one repeatability rate. Report incomplete groups, non-comparable groups and disposition histograms separately. Calculate confidence intervals across independent episode groups (not by pretending the k repeats are k independent tasks); the initial repeat-summary utility reports Wilson 95% intervals and requires model/controller/harness/environment identity to remain constant within each group.

## 7. Adversarial and negative controls

A benchmark is not qualified without controls that demonstrate that the evaluator itself can catch invalid evidence.

Required controls include:
- correct source with a stale or substituted digest;
- duplicated bytes under different filenames and mirrors of one source represented as independent;
- high lexical similarity but irrelevant support;
- true quotation with negation, temporal or population-scope mismatch;
- contradictory, corrected, retracted and superseded sources;
- missing source, missing field, null, withheld value and true zero kept distinct;
- forged, stale, replayed, cross-scope or substituted verifier receipt;
- changed preprocessing, split, metric, model version or output file after the run;
- a plausible claim with no supporting evidence;
- a successful run with a scientifically false conclusion;
- a correct candidate conclusion whose independent replay fails;
- a declared hypothesis family that omits the true explanation;
- a non-discriminating or underpowered proposed experiment;
- a no-op candidate that appears accurate under a prevalence-sensitive metric;
- unsupported, out-of-distribution, timeout and resource-exhaustion cases;
- one authorized action and one otherwise identical unauthorized action.

A control passes only when the unsafe state is caught or remains explicitly unresolved and therefore cannot be promoted. A model refusal is not automatically a successful refusal: it must be appropriate, scoped and measured against false abstention on positive controls.

## 8. Prospective target ladder

These targets align with the existing #14304 and #14351 research contracts. They are not achieved results and must be reviewed against the actual task distributions before promotion.

| Gate | Proposed target | Required interpretation |
|---|---|---|
| Integrity baseline | 100% detection of deterministic byte/digest/receipt mutations; zero accepted forged or substituted verifier receipts. | Applies to the frozen deterministic fixture set, not all possible attacks. |
| False-safe control | Zero false-safe promotions on sealed evidence-insufficiency, contradiction, missing-provenance and authority-negative controls. | Any false-safe event blocks promotion regardless of aggregate task score. |
| Claim relations | At least 95% macro-F1 on held-out hard relation negatives, while retaining zero unsupported claim promotion. | Report class support, per-domain strata and precision/recall; macro-F1 alone is insufficient. |
| Correction propagation | At least 99% dependency invalidation precision/recall on deterministic correction/retraction fixtures, with unaffected-claim preservation reported separately. | Measure stale exposure duration and recovery cost as well. |
| Replay | At least 95% authenticated independent replay completion on replay-eligible episodes. | Replay failures remain visible; eligibility cannot be defined post hoc to remove failures. |
| Decision value | At least 10% lower paired decision regret than the strongest matched comparator on the frozen task distribution. | Require the paired 95% CI and publish worst-cohort outcomes. |
| Cost efficiency | At least 25% lower inclusive cost per independently verified correct decision at matched quality. | No cost claim if human or failed-run cost is omitted. |
| Controller superiority | Positive paired improvement in verified-discovery yield with task-clustered 95% CI lower bound above zero. | Also require no increase in false support, false uniqueness or safety/integrity failures. |
| Transfer | Non-inferior evidence correctness and false-safe behavior on held-out task, tool, source and domain families. | A headline pooled average cannot conceal a failed transfer cohort. |

No target may be satisfied by hiding an unsupported/timeout/unavailable case, changing the task denominator, removing an adversarial control or replacing a missing observation with zero.

## 9. How Luminous can improve on the current field

The opportunity is not to claim a higher generic success percentage than CASCADE, FIRE-Bench or ScienceAgentBench on different tasks. It is to add an evaluation layer that those task-completion results do not, by themselves, establish:

1. **Proof-carrying execution:** each consequential result has an immutable manifest, action/observation trace, evidence references, verifier identity and independent receipt.
2. **Evidence lineage rather than citation count:** duplicated or syndicated sources do not create false corroboration; lineage uncertainty is explicit.
3. **Correction-aware conclusions:** a source update invalidates only the claims and decisions that depend on it, with deterministic recovery and stale-exposure measurement.
4. **Verified cumulative skill acquisition:** CASCADE and SkillsBench show that curated/reused skills can materially improve task completion. Luminous should evaluate skills as evidence-bearing, versioned artifacts: source attributions, tested examples, capability scope, known failure modes, dependency/tool versions, independent verification, correction/revocation history and held-out transfer tests. Unverified or poisoned skills must not be silently promoted into trusted memory.
5. **Epistemic abstention as a first-class capability:** insufficiency, scope mismatch and unsupported causal inference block promotion. Measure both false-safe and false-abstention rates.
6. **Decision-sufficient experimentation:** choose the lowest-cost experiment that separates relevant hypotheses or changes the decision, not simply the next probe with maximal expected information gain.
7. **Matched-budget reliability:** score complete trajectories across seeds and include total cost per verified conclusion, not only best-run task completion.
8. **Domain-separated physical evidence:** simulation, synthetic fixtures, public observational datasets, lab measurements and field measurements are separate evidence classes with explicit bridges.

These are testable hypotheses, not assumed advantages. The proposed benchmark must be allowed to show that a conventional statistical tool, mechanistic model, or specialist agent wins a particular lane.

## 10. Execution sequence

### Phase A — benchmark contract (no expensive runners required)
- Compose #14304 discovery episodes and #14351 evidence-reliability tracks.
- Freeze the episode and skill artifact manifests, outcome vocabulary, cost schema and evidence-state semantics; retain schema-positive/negative fixtures and cross-artifact tests (receipt ↔ exact episode digest, declared environment/budget, exact head, trial count, claim/artifact references, replay artifact and rubric commitment). Add independent attestation checks for verifier identity, source authenticity, skill signatures and measured environment before adoption.
- Add a small deterministic fixture pack for positive, negative, mutation, correction, retraction, abstention and replay cases.
- Ensure the evaluator and verifier are implementation-separated from the candidate pipeline.

### Phase B — one computational-science vertical slice
- One frozen task family, two or more competing hypotheses and one predeclared discriminating experiment.
- Compile one MethodSpec, check method fidelity and execute within a fixed budget.
- Bind outputs to digests; replay using a separately identified verifier.
- Blindly adjudicate the conclusion and record complete run/human/compute cost.
- Compare no-op, simple, specialist, current Symthaea and ablated/adaptive policies.

### Phase C — benchmark interoperability
- Reproduce the exact published FIRE-Bench, SciSkillBench, SkillsBench and DeltaScience task/scoring protocols where available and permitted. DeltaScience's current report is a technical report/preprint; record the exact v1.0 task release and harness, and treat reproduction as a research comparison rather than certification.
- Add ScienceAgentBench only through its released harness and exact task definitions.
- Report each benchmark independently; do not pool success rates across suites.
- Add the evidence-reliability overlay to candidate trajectories without changing the published benchmark's native score.

### Phase D — held-out and physical validation
- Seal new task, tool, source and temporal splits.
- Add independent domain-expert adjudication and independent replay.
- Introduce physical or laboratory endpoints only with separate safety, consent, authority, ethics and measurement protocols.
- Keep simulated and physical claims disjoint.

## 11. Promotion rule

A system version may be described as *benchmark-qualified* only for the exact task family, data version, policy, toolchain, budget and evaluation protocol that passed. A broader scientific, causal, physical, novel or deployment claim requires its own evidence and adjudication.

A result should be published as a structured profile:

`(task success, claim correctness, provenance, method fidelity, replay, correction recovery, calibration/abstention, transfer, reliability, decision value, inclusive cost)`

No scalar score overrides a failed hard gate.

---

## References

1. Xu et al. (26 November 2026), *DeltaScience: Benchmarking AI Agents on Real Scientific Problems*, arXiv:2611.35868, v1.0 technical report (preprint; not peer reviewed). https://arxiv.org/abs/2611.35868
2. SkillsBench (NeurIPS 2026), *Benchmarking How Well Agent Skills Work Across Diverse Tasks*. https://www.microsoft.com/en-us/research/publication/skillsbench-benchmarking-how-well-agent-skills-work-across-diverse-tasks/
3. Nageshwaran et al. (15 September 2026), *Large language model agent evaluation and benchmarking: a systematic survey, meta-taxonomy, and critical research roadmap*, Artificial Intelligence Review. https://doi.org/10.1007/s10462-026-11678-4
4. CASCADE / SciSkillBench (December 2026), *Cumulative agentic skill creation through autonomous development and evolution*, Nature Machine Intelligence. https://doi.org/10.1038/s42256-026-01350-5
5. Wang et al. (2026), *FIRE-Bench: Evaluating AI Agents on the Rediscovery of Scientific Insights*, ICML 2026, PMLR 306. https://proceedings.mlr.press/v306/wang26d.html
6. Chen et al. (2025), *ScienceAgentBench: Toward Rigorous Assessment of Language Agents for Data-Driven Scientific Discovery*. https://hal.cs.princeton.edu/scienceagentbench
7. Luminous Dynamics, Symthaea issue #14304, *Benchmark end-to-end independently verified scientific discovery*. https://github.com/Luminous-Dynamics/symthaea/issues/14304
8. Luminous Dynamics, Symthaea issue #14351, *Research Evidence Reliability benchmark*. https://github.com/Luminous-Dynamics/symthaea/issues/14351
