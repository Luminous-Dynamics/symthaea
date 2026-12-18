# HCT-001 — Human Creative Transfer and Agency Study

**Programme:** Luminous Creative Intelligence (LCI)  
**Version:** 0.1  
**Date:** 2026-12-18  
**Status:** protocol draft; not preregistered; no participant recruitment or confirmatory execution authorized  
**Repository anchor:** Luminous-Dynamics/symthaea at main HEAD b07c67d1a72e4d74865b976e884cd264ae4afe52 when this protocol branch was created

## 1. Purpose

HCT-001 tests a different question from VART-WORLD-CREATIVE-001.

- VART asks whether Symthaea can improve a bounded digital world through embodied experience, proposals, edits, memory and counterfactual evaluation.
- HCT asks whether people become more capable creators after collaborating with AI and the Luminous systems, including when assistance is withdrawn.

The target is durable human capability, not just a better artifact during an assisted session.

Primary question:

> Does a human-first, agency-preserving collaboration workflow using Symthaea and selected Mycelix, Symtropy and Sol-Atlas capabilities improve a person's ability to solve a novel creative problem independently after a delay, compared with human-only work, unrestricted general-purpose AI assistance, and a structured human-first AI workflow?

This protocol does not claim that current systems already achieve that result.

## 2. Non-duplication and evidence boundary

HCT-001 is not a successor implementation of VART, ART-EYE-BENCHMARK-001, or GWE-SIB-001.

- Do not reuse VART confirmatory fixtures, seeds, outcomes, thresholds, or spent hidden material.
- Do not infer human learning from VART world-improvement metrics.
- Do not treat ART-EYE receipt integrity, visual-state preservation, aesthetic scores, or preference Elo as evidence of human creative development.
- Keep HCT participant records and outcomes in a separate data/evidence namespace with separate consent, retention and access policy.
- Cross-reference only public protocol semantics, not hidden data or outcome-derived tuning.

The VART research drafts remain separate and retain their own claim ceiling and authorization gates. The visual-state work remains complementary: it can evaluate whether an artifact was faithfully edited, not whether a human became more creative.

## 3. Theory of change

LCI should act as a capability scaffold:

1. The human frames a problem and records an initial interpretation before AI suggestions are shown.
2. Symthaea helps expose assumptions, create analogies, propose reframings and maintain distinct idea branches.
3. The human chooses whether to diverge, deepen, critique, or test an idea.
4. Mycelix-supported collaboration can bring in human contributors while preserving consent, source and contribution history.
5. Symtropy can test bounded physical or computational consequences in a declared simulation.
6. Sol-Atlas can support spatial reasoning and spatial/temporal decision exploration.
7. The human reflects on what worked and what they would do independently next time.
8. Scaffolding is reduced according to observed task performance and explicit user choice.
9. A delayed, unseen task is completed without AI assistance to test transfer.

The system must not infer private psychological states or silently assign a fixed creativity/personality profile. Scaffolding decisions use observable task evidence, user preference and explicit consent.

## 4. Hypotheses

H1 — Primary independent-transfer contrast: participants assigned to LCI show greater baseline-adjusted delayed unaided transfer than participants assigned to the faithful THINK_FIRST_AI condition.

H2 — Human-first value: THINK_FIRST_AI improves delayed unaided transfer relative to unrestricted OPEN_AI assistance.

H3 — Diversity protection: LCI does not materially reduce between-participant idea diversity relative to human-only work.

H4 — Artifact quality: on tasks with objective constraints, LCI-assisted artifacts satisfy at least as many constraints as matched AI-assisted workflows, without relying on a single taste-weighted score.

H5 — Agency and ownership: LCI does not reduce participants' perceived agency, authorship, or control relative to human-only work; contribution histories make the source of substantive changes inspectable.

H6 — Far transfer: any capability gain extends to at least one task family that was not practiced during the intervention.

All hypotheses remain proposed. They become confirmatory only after the study design, primary contrasts, scoring rubrics, sample size, analysis and stopping rules are frozen and independently reviewed.

### 3.1 Existing empirical evidence and the actual novelty claim

The human-first interaction pattern is supported by relevant prior evidence. Wong and Qiu (2026) randomized 196 university students to human-only, unrestricted ChatGPT, or a “think first, ChatGPT later” condition in which participants generated ideas before using AI to refine them. The guided group later outperformed both comparison groups on an unaided creative invention task. This makes THINK_FIRST_AI a strong active comparator, not a novel LCI invention. DOI: https://doi.org/10.1007/s10648-026-10118-7.

Other controlled studies report that high or frequent cognitive offloading can impair later unaided performance, persistence or skill growth, while a preregistered writing study found that AI examples and AI-supported practice can improve subsequent performance. The overall evidence is conditional on task and assistance design, not a universal benefit or harm. References: https://arxiv.org/abs/2604.04721; https://arxiv.org/abs/2608.23543; https://doi.org/10.1016/j.ipm.2026.105046; https://arxiv.org/abs/2502.02880.

Therefore HCT-001 tests an incremental proposition: whether LCI's cross-domain, agency-preserving scaffolding, idea-branch retention, team-diversity support and evidence-bearing simulation/spatial handoffs add value over a faithful think-first baseline. Assistance exposure and direct-answer/offloading modes must be measured. Do not interpret frequent tool use as a positive outcome. The study must measure persistence, independent effort, confidence calibration, near transfer, far transfer and delayed retention separately.

## 5. Experimental conditions

Use four parallel randomized arms. The primary confirmatory contrast is **LCI versus THINK_FIRST_AI**. HUMAN_ONLY and OPEN_AI remain necessary reference arms; secondary contrasts test THINK_FIRST_AI versus OPEN_AI, and LCI versus each reference. Use a preregistered hierarchical testing sequence or Holm adjustment rather than selecting favorable comparisons after observing outcomes. The same task brief, time budget, external information allowance and model/backend access must be held constant where the condition permits it.

A. HUMAN_ONLY  
Participants work independently or with their assigned human team, without generative AI.

B. OPEN_AI  
Participants use a current general-purpose AI assistant freely within a defined time and compute budget. Human prompting and editing are logged with consent.

C. THINK_FIRST_AI  
Participants first record an independent problem framing and idea set, then use AI for critique, counterexamples, development and verification. The human retains selection authority.

D. LCI  
Participants use the THINK_FIRST protocol plus explicit creative-move scaffolding, branch preservation, optional role-diverse perspectives, and task-relevant system handoffs. Symtropy and Sol-Atlas are activated only for tasks where simulation or spatial reasoning is relevant. Mycelix services are used only when collaboration, rights, provenance or knowledge exchange is required.

No arm is deliberately given a weaker base model. For causal comparisons, freeze model names/versions, system prompts, retrieval sources, tool permissions, maximum tokens, wall-clock budgets, hardware class and output settings. Where an industry application uses a materially different model or proprietary workflow, evaluate it in a separate workflow tournament rather than silently mix it into the causal experiment.

## 6. Task domains

The first study should be deliberately bounded. Do not attempt to validate every LCI domain at once.

Core cohort A — design and spatial problem-solving:
- A water-smart, shade-rich community courtyard challenge.
- Explicit site assumptions, accessibility constraints, maintenance budget and water restrictions.
- No actual site access, construction, municipal endorsement or permission is implied.
- Sol-Atlas supports spatial representation and decision-relevant information; Symtropy evaluates only explicitly modeled physical properties.

Core cohort B — scientific/engineering ideation:
- A novel, bounded design problem with a known constraint set and a held-out family of variants.
- Symthaea supports analogical search, problem reframing and hypothesis generation.
- Symtropy evaluates declared simulation properties, not real-world performance unless independently measured.

Far-transfer cohort:
- A distinct creative domain such as music composition, narrative design or a civic-service concept.
- It must not share the training task's core representation or answer template.
- A far-transfer task is scored by domain-appropriate reviewers and is not reduced to semantic distance alone.

Use public benchmark material only where the license and terms allow the intended research use. Keep hidden evaluation tasks outside the development repository. Publish task templates and rubrics only when doing so does not contaminate a later held-out evaluation.

## 7. Schedule and allocation

Recommended structure:

- T0 baseline: unaided task and baseline capability measures.
- Intervention: four to six practice sessions over two to four weeks, with equal scheduled time across arms.
- T1 immediate: assisted artifact quality, process measures and immediate reflection.
- T2 delayed: an unseen unaided task two to four weeks after intervention.
- T3 optional retention: a second unaided task after a longer interval.

Use parallel assignment for the primary experiment to avoid carry-over from AI exposure contaminating later conditions. Stratify randomization by prior domain experience and relevant access needs. If teams are studied, randomize at team level and analyze team clustering rather than treat each teammate as an independent observation.

Do not set final confirmatory N from convenience. First run a usability/procedure pilot (provisionally 24–48 participants, subject to ethics and feasibility) that is explicitly not an efficacy test. It can test task difficulty, timing, instrumentation, blinding, participant burden, attrition and scoring reliability; it is not a stable estimator of a small effect or a substitute for power simulation.

For scale only, a simple independent two-group t-test approximation at 90% power requires about 527 participants per arm to detect d=0.20 at two-sided alpha=.05, or about 622 per arm at two-sided alpha=.025. A one-sided alpha=.025 non-inferiority test with a 0.10-SD margin requires roughly 2,103 participants per arm when the true difference is zero. These are illustrative unadjusted estimates, not final sample sizes: baseline adjustment may improve precision, while multiplicity, attrition, evaluator/task clustering, imperfect reliability and team-level randomization may increase the required N.

The first confirmatory design should power the LCI-versus-THINK_FIRST_AI primary contrast. The 0.10-SD population-diversity margin remains provisional; make a formal diversity non-inferiority claim only if that estimand is separately powered. Otherwise report the diversity effect and uncertainty interval without claiming preservation. Use blinded pilot variance with uncertainty bounds and prospective simulation to choose N. If adequate power is infeasible, narrow the claim or treat the work as feasibility research; do not quietly lower power or widen the margin after seeing outcomes.

A pilot that exposes outcome magnitudes and is then used to alter interventions or metrics is development data. Confirmatory testing must use fresh participants and fresh held-out tasks.

## 8. Outcomes — do not collapse creativity to one scalar

### Primary efficacy outcome

Delayed unaided transfer: blinded, domain-appropriate evaluation of the T2 task, adjusted for T0 baseline. The scoring rubric must separately report:

- Divergent quality: originality, flexibility and useful variety.
- Convergent quality: correctness, constraint satisfaction and feasibility.
- Elaboration: clarity, detail and developmental completeness.
- Evidence quality: support, uncertainty disclosure and testability where relevant.

The exact primary estimator and rubric must be frozen before confirmatory execution.

### Primary population-level guardrail

Between-participant diversity: the degree to which participants explore distinct conceptual mechanisms, solution families and perspectives. Use a combination of blinded human category coding and calibrated semantic/structural measures. Report within-person diversity separately from between-person diversity.

Do not use raw embedding distance as a substitute for originality or usefulness.

### Secondary outcomes

- Individual fluency and flexibility.
- Novelty and originality judged against a lawful, frozen reference corpus.
- Constraint satisfaction and independent feasibility review.
- Human contribution share and idea ancestry.
- Self-reported agency, ownership, confidence and satisfaction using a preselected, documented instrument.
- Time, tool calls, compute and monetary cost.
- Human engagement and collaboration quality.
- Realized prototype quality where a safe, permissioned test is possible.

Keep professional taste disagreement visible. Report pairwise preference, technical correctness, usability, and aesthetic appeal as separate signals. Do not average genuine differences in taste into a false consensus.

### Contribution attribution

A contribution ledger can identify events such as human seed, human reframing, AI proposal, human modification, external collaborator contribution, simulation result, spatial edit and final selection. It cannot automatically prove legal authorship, originality, or the causal value of a contributor. Attribution requires transparent rules, participant review and dispute correction.

## 9. Analysis and anti-gaming

- Preregister estimands, primary contrasts, exclusion rules, missingness handling, clustering, multiplicity, evaluator blinding and stopping rules.
- Report confidence intervals and effect sizes, not only p-values.
- Preserve all randomized participants in the intention-to-treat analysis where appropriate.
- Keep exploratory analysis visibly separate from confirmatory analysis.
- Use at least two independent human raters for subjective dimensions; measure inter-rater agreement and preserve disagreement.
- Calibrate automated judges against held-out human ratings and report judge model/version.
- Run sensitivity analysis for evaluator severity, domain expertise, participant experience and attrition.
- Freeze task families and hold out entire families or structural variants, not only paraphrases.
- Prevent model/prompt optimization against confirmatory tasks and feedback.
- Retain negative, null and failed results with source and analysis lineage.

## 10. Proposed acceptance criteria — targets, not results

The following are candidate thresholds to review during protocol development, not observed performance:

- Primary transfer: target a minimum practically meaningful effect of 0.20 standard deviations versus the strongest active baseline, with a multiplicity-adjusted confidence interval excluding zero before claiming superiority.
- Diversity guardrail: provisionally reject a loss greater than 0.10 standard deviations versus HUMAN_ONLY; the final margin must be justified from pilot reliability and stakeholder review, then frozen prospectively.
- Agency guardrail: no material reduction in self-reported ownership/control or independently coded human contribution relative to THINK_FIRST_AI.
- Feasibility: no increase in violated hard constraints; uncertain or unmodeled properties remain explicitly unknown.
- Reproducibility: exact task/model/tool/environment identities, deterministic replay where applicable, and complete event lineage for all analyzed sessions.
- Cost: publish the quality/transfer/diversity frontier per participant-hour and per compute/currency budget. Do not call an approach more efficient unless it is compared at matched quality and scope.

If LCI improves assisted artifact quality but not delayed unaided transfer, the appropriate conclusion is workflow assistance, not human creative development. If individual performance rises while between-person diversity falls beyond the guardrail, the result is mixed, not an unqualified success.

## 11. Ethical and privacy boundaries

- Obtain appropriate independent ethics review and informed consent before recruitment or collection of participant data.
- Start with adults; any later work with minors requires a separate design and safeguards.
- Participation, publication, attribution and use of work for model training are separate permissions.
- Default to private/local session storage. Mycelix publication or contribution receipts are opt-in, scoped and revocable for future use where technically possible.
- Do not infer diagnosis, personality, intelligence, emotional state or protected traits.
- Do not condition access to tools, credentials, funding or services on a creativity score.
- Participants can export, correct and delete personal records subject to clearly explained research retention rules.
- Never represent a generated simulation, prototype rendering or design proposal as a physically verified outcome.

## 12. Claim ladder

1. Protocol and fixtures validated: no efficacy claim.
2. Usability pilot completed: usability/procedure observations only.
3. Confirmatory randomized study completed with fresh tasks and qualified analysis: bounded statement about the tested population, domains and time window.
4. Independent replication and cross-domain transfer: broader, still bounded statement.
5. Multi-site, diverse-population and real-world validation: possible generalization to the tested classes of creative work.

No result from this study would prove general intelligence, consciousness, universal creativity, or a population-wide increase in human flourishing.

## 13. Dependencies and next actions

- Symthaea owns cognitive scaffolding, creative moves and the human-facing interaction policy.
- Mycelix owns consented contribution, attribution, collaboration and knowledge/evidence custody using existing services; do not create a parallel idea graph or claim the present Attribution Registry already proves creative authorship.
- Symtropy owns deterministic simulation and physical model evidence; simulation remains simulation.
- Sol-Atlas owns spatial entities, spatial-temporal evidence and its existing decision/EVSI mechanisms; do not build a second GIS or EVSI engine.
- HCT-001 is the human capability study. VART remains the separate machine/world-improvement study.

Before execution: review this protocol with the owners of the four public repositories, verify the actual adapter APIs at exact heads, obtain ethics review, freeze an independent protocol package, and then run a non-efficacy usability pilot.


## 14. First concrete development task: LCI-LDS-001

The first public task pack is **LCI-LDS-001 — Living Design Studio: Heat–Rain Courtyard**:

- Specification: `docs/research/LCI_LDS001_LIVING_DESIGN_STUDIO_TASK_PACK_V0_1.md`
- Machine-readable synthetic fixture: `docs/research/LCI_LDS001_LIVING_DESIGN_STUDIO_TASK_PACK_V0_1.json`
- Fixture integrity validator: `scripts/validate_lci_lds001_task_pack.py`
- Adversarial integrity tests: `scripts/test_validate_lci_lds001_task_pack.py`

It defines a 20 m × 12 m fictional courtyard, a fixed gate-to-door route, two accessible rest pads, shade geometry, abstract planting modules, mature/establishment water budgets, a 25 mm reference storm, synthetic runoff/detention arithmetic, a maintenance ceiling and a 100-LBC budget. The design score is a vector: feasibility and declared quantities are kept separate from blind human preference and taste disagreement.

The fixture is public development material, not a held-out task. The validator checks task-pack arithmetic and structural consistency only; it does not validate candidate plans or simulate a real site. Confirmatory variants must be generated and held by an independent custodian, changing at least three task dimensions. The public task must not be used as confirmatory HCT evidence.

All three authorizations remain false. No real-site suitability, species recommendation, physical benefit, accessibility certification, human learning or SOTA improvement is claimed.


## 15. Candidate submission and executable feasibility receipts

The first candidate-level evaluator is now part of the public LCI-LDS-001 task pack:

- Candidate submission schema: \`docs/research/LCI_LDS001_CANDIDATE_SCHEMA_V0_1.json\`
- Evaluator contract and CLI: \`docs/research/LCI_LDS001_CANDIDATE_EVALUATOR_V0_1.md\`
- Synthetic example candidate: \`docs/research/LCI_LDS001_CANDIDATE_EXAMPLE_V0_1.json\`
- Evaluator implementation: \`scripts/evaluate_lci_lds001_candidate.py\`
- Adversarial test suite: \`scripts/test_evaluate_lci_lds001_candidate.py\`

The evaluator is dependency-free Python and deliberately limits v0.1 geometry to axis-aligned rectangles and finite-width orthogonal overflow routes. It returns machine-readable per-constraint receipts, distinguishing malformed input from valid-but-infeasible proposals. It checks declared module overlap and placement, access/rest clearances, shade coverage and support points, cistern/no-dig clearance, water, storm detention/overflow, cost and maintenance. It does not score creativity or aesthetics.

A synthetic candidate example has also been added as a software fixture. Its quantities were independently cross-checked against the published fixture arithmetic: 100 m² planted, 220 L/week mature demand, 410 L/week establishment demand, 78.6302 LBC including contingency, 10.9 staff-hours/month, and 0.4243 m³ modelled overflow. This independent arithmetic/structure cross-check is not a run of the Python evaluator.

The Python evaluator and its adversarial tests have not been run locally or by CI. GitHub Actions workflows were skipped at the last inspected PR head; no passing check is claimed. All study, confirmatory-execution and scientific-claim authorization flags remain false.
