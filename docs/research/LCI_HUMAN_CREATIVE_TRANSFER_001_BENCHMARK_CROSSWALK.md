# HCT-001 — Benchmark and Industry Crosswalk

**Date:** 2026-12-18  
**Status:** research comparison; no comparative performance results claimed

## 1. Positioning

LCI should not attempt to win a generic image-generation or writing leaderboard by rebuilding foundation models. The strategic unit of comparison is the complete human-tool workflow, with the same underlying model and resource budget wherever possible.

The differentiated question is:

> Does the workflow produce valuable work while preserving or increasing human agency, independent capability, collective diversity and verifiable real-world execution?

## 2. External references

| Reference | Coverage and contribution | How HCT-001 should use it | Limitation for LCI's primary question |
|---|---|---|---|
| AGC-Bench (2026) | 78 datasets across brainstorming, problem solving, STEM, narrative, figurative language and humor; a psychometrically calibrated judge and public model leaderboard. | AI-only baseline and selected task families; report exact model/version and per-domain scores. | Measures model creativity, not longitudinal human skill growth. Its release distinguishes 67 text benchmarks in the primary analysis and 11 multimodal scenarios. |
| Human Creativity Benchmark (2026) | Professional judgments across five creative domains and three workflow phases; separates shared, checkable standards from taste-driven disagreement. | Borrow pairwise preference, scalar subdimensions and written rationale; keep technical correctness, usability and visual/taste judgments separate. | Product/design outputs and workflow phases do not directly measure delayed unaided learning or physical/spatial evidence. |
| HAI3C | Studies human–AI co-creative work in theoretical science and wider creative practice; values human engagement, exploration diversity, human share of outcome, branches and milestones. | Seek collaboration or contribute a spatial/engineering/embodied task family; reuse the collaboration-evaluation principle rather than create a competing general consortium. | Current public focus is not a complete four-system physical/spatial qualification framework. |
| Adobe Creative Agent / Firefly / Creative Cloud (Nov 2026 announcements) | Agentic multi-step creative workflows, editable project artifacts, multi-model choice, and local MCP integrations to creative applications. | Production-workflow comparator and potential interoperability target. Hold base models, time, and editing access constant in causal studies. | Public announcements reviewed describe workflow and production capabilities, not a delayed unaided human-transfer evaluation. |
| Human–AI collaboration research | Finds benefits and risks that depend on division of cognitive labor; individual quality gains can coincide with reduced population-level diversity. | Treat human-first ideation, role allocation, independence and group diversity as explicit experimental factors. | Findings are task/population-specific; they do not predict LCI outcomes. |

## 3. Exact public sources

- AGC-Bench paper: https://arxiv.org/abs/2607.01152
- AGC-Bench dataset and release card: https://huggingface.co/datasets/agcbench-2026/AGC-Bench
- Human Creativity Benchmark paper: https://arxiv.org/abs/2606.30561
- HCB dataset: https://huggingface.co/datasets/contralabs/HumanCreativityBenchmark
- HAI3C: https://hai3c.org/
- HAI3C science programme: https://hai3c.org/science/
- HAI3C creative practice: https://hai3c.org/practice/
- Adobe Firefly expansion, 2026-11-10: https://news.adobe.com/news/2026/11/adobe-firefly-expands
- Adobe Creative Cloud agentic workflows, 2026-11-10: https://news.adobe.com/news/2026/11/adobe-transforms-creative-cloud-tools
- Human–AI transmission-chain study, 2026-10-27: https://arxiv.org/abs/2610.37916
- Human–AI co-creation and collective search: https://arxiv.org/abs/2602.10001
- Large-scale human/LLM divergent creativity comparison: https://www.nature.com/articles/s41562-025-02331-1

## 4. Internal repository crosswalk

The following is a source-level map, not a claim that the features are all integrated, qualified or externally validated.

### Symthaea

- HDC analogy and cross-domain analogy mechanisms can propose structurally related concepts. They are candidate generators, not proof that an analogy is valid.
- Curiosity drives and metacognitive monitors are possible scaffolding mechanisms; their usefulness for human skill transfer must be tested.
- symthaea-atelier and symthaea-muse have closed creative feedback loops and domain-specific critics. Self-evaluation is not a substitute for blind human assessment.
- The creativity domain in symthaea-psych-bench explicitly documents that several legacy tasks are HDC-algebra sanity checks on synthetic vectors, not creativity measurements.
- The grounded RAT/DAT module is a useful substrate qualification path, but it measures embedding-space properties and/or scores a supplied word list; it does not yet demonstrate Symthaea's own generative creativity.
- The alternate-uses divergent module's random HDC prototypes and distances must not be reported as semantic originality. Real text, external semantic resources, human norms and blinded evaluation are needed.
- VART-WORLD-CREATIVE-001 remains machine/world improvement, not human learning.
- ART-EYE-BENCHMARK-001 and GWE-SIB-001 address visual edit/state correctness and evidence integrity, not human creative transfer.

Relevant files:
- crates/domains/symthaea-psych-bench/src/benchmarks/creativity/mod.rs
- crates/domains/symthaea-psych-bench/src/benchmarks/creativity/grounded.rs
- crates/domains/symthaea-muse/src/creative_agency.rs
- crates/domains/symthaea-atelier/src/creative_loop.rs
- docs/research/VART_WORLD_CREATIVE_001_RUNTIME_ADAPTER_V1.md

### Mycelix

- Mycelix Knowledge is the existing distributed knowledge graph. Do not use its truth/confidence engine to vote on aesthetic value or to turn exploratory ideas into factual claims.
- Mycelix Attribution provides dependency usage, attestations and reciprocity mechanisms. That does not by itself prove authorship or originality of a creative artifact; HCT needs an explicit, consented contribution-event adapter and review process.
- Mycelix Craft, Praxis, DeSci and Music are existing adjacent application surfaces. Check actual build/deployment maturity at the exact head before treating any as production capability.
- Store factual claims, evidence and review outcomes separately from ideas, inspirations, rejected hypotheses and subjective taste.

### Symtropy

- Reuse its deterministic simulation, evidence and existing mycelium benchmarks.
- The MYCO-3D-KNOWN-TRUTH-001 fixture is a useful model for known-ground-truth spatial/topological test design. Its own status says protocol defined / execution not run; it is not evidence of human creativity or biological accuracy.
- Keep simulation outcomes bounded to the declared model, scenario and physical assumptions.

### Sol-Atlas

- Reuse existing spatial entity, provenance, uncertainty and decision-analysis infrastructure.
- Earth Observability / detection-to-decision research explicitly says not to build a second EVSI engine: use the existing discrete EVSI kernel and spatial sampling programme.
- Sol-Atlas can support spatial design and investigation, but the existence of a map or visualization is not evidence of site suitability or engineering approval.

## 5. Proposed scorecard

Do not report a single creativity scalar. Publish a vector of outcomes:

1. Delayed unaided transfer.
2. Divergent quality: fluency, flexibility, originality, elaboration.
3. Convergent quality: correctness, constraint satisfaction, feasibility.
4. Within-person idea diversity.
5. Between-person / group diversity.
6. Human contribution and idea ancestry.
7. Agency, ownership and satisfaction.
8. Spatial/physical performance under separately declared evidence tiers.
9. Time, compute, cost and tool friction.

Report the distribution of professional preferences where taste legitimately differs. A model can be better on technical correctness while a professional prefers another aesthetic direction; those are not contradictory observations.

## 6. Competitive targets

These are proposed targets for study design, not current results or SOTA claims.

### Primary target: independent human capability

A confirmatory study should be designed around a prospective smallest effect size of interest, provisionally 0.20 standard deviations on delayed unaided transfer. Power and sample size must be justified by blinded pilot variance and the planned multiplicity strategy.

### Diversity protection

A provisional non-inferiority margin of 0.10 standard deviations versus human-only between-participant diversity is suggested for protocol review. Justify it using measure reliability, stakeholder impact and pilot measurement error before freezing the confirmatory study. Do not adjust it after outcomes are unblinded.

### Artifact quality

Use HCB-style expert judgments and objective tests. Compare the same base models, prompt/task, wall-clock budget, editing tools and compute. Show results by workflow stage: ideation, construction/mockup and refinement.

### Physical and spatial outcomes

Require:
- known-truth synthetic tests;
- held-out geometry, scene, sensor or environment families;
- objective constraints and independent reviewers;
- explicit uncertainty, abstention and out-of-domain handling;
- simulation/observation/physical verification labels;
- source and scenario digests.

### Efficiency

Publish Pareto frontiers for quality, human transfer, diversity, time, cost and compute. No claim of superiority is valid if LCI uses a materially larger budget without disclosing it.

## 7. What beating SOTA means here

A responsible LCI result could be:

- AGC-Bench: comparable or strong AI idea-generation performance on selected relevant domains, without treating this as the core claim.
- HCB: competitive artifact quality at the relevant workflow phase, preserving the separation between checkable quality and taste.
- HAI3C: a measurable improvement in human share of outcome and diversity of explored directions, with potential collaboration rather than duplication.
- Adobe: interoperability and workflow complementarity, not a claim of superior image/video editing.
- Human capability: demonstrably better delayed unaided transfer than the strongest matched active baseline.
- Real-world work: successful independently reviewed prototypes or spatial plans with explicit permissions and evidence.

No SOTA claim should be made until exact model versions, source revisions, dataset licenses, evaluation scripts, compute budgets, human ratings and confidence intervals are published.


## 8. Human-learning evidence update (reviewed 2026-12-18)

The human-transfer rationale is no longer speculative, but the evidence is task-dependent and sometimes points in opposite directions. HCT-001 should be designed as a replication/extension programme, not as the first test of whether “think first, AI later” works.

### Direct creative-transfer evidence

Wong and Qiu (published April 2026) randomized 196 university students to human-only, unrestricted ChatGPT, or guided “think first, ChatGPT later” conditions. The guided group first generated its own ideas, then used ChatGPT to improve, develop and evaluate them. On a later unaided creative invention task, the guided group outperformed both human-only and unrestricted-AI groups; the unrestricted-AI group’s independent creativity fell back to around the human-only level. Process analysis associated the guided group’s result with refinement of self-generated ideas rather than asking the model to generate the answers.

- WONG, Sarah Shi Hui, and Sophia Xuefei QIU (2026). *Think first, ChatGPT later: Guiding human-AI collaboration for learning gains in independent human creativity*. Educational Psychology Review 35(1), 1–48. DOI: https://doi.org/10.1007/s10648-026-10118-7
- Institutional record and abstract: https://ink.library.smu.edu.sg/soss_research/4441

**Design implication:** THINK_FIRST_AI is not an optional weak baseline. It is the strongest directly relevant active comparator and must be implemented faithfully. LCI's incremental claim is whether cross-domain scaffolding, sustained human agency, collaborative diversity and evidence-bearing tool handoffs add measurable value over that method.

### Evidence that over-offloading can impair learning

- Liu et al. (April 2026), *AI Assistance Reduces Persistence and Hurts Independent Performance*, report randomized trials with 1,222 participants across mathematical reasoning and reading-comprehension tasks. AI support improved immediate performance but was followed by worse unaided performance and greater likelihood of giving up when assistance was removed. https://arxiv.org/abs/2604.04721
- Wu et al. (August 2026), *How AI Assistance Affects Human Skill Development: A Study of Learning with Logic Puzzles*, report that participants requesting more on-demand AI help performed worse after assistance was withdrawn; greater independent reasoning was associated with larger latent-ability gains. https://arxiv.org/abs/2608.23543
- Ding et al. (2026), *More vs. less cognitive offloading from AI assistants*, compare 130 participants assigned to no-AI, high-offloading recommendations, moderate-offloading analytical support, or low-offloading evaluative feedback. High-offloading improved immediate accuracy/time but reduced later skill growth; moderate- and low-offloading conditions showed positive skill gains. DOI: https://doi.org/10.1016/j.ipm.2026.105046

### Evidence that AI can also support learning

Lira et al. (2025), *Learning not cheating: AI assistance can enhance rather than hinder skill development*, report two preregistered experiments in cover-letter writing where AI-supported practice improved later writing-test performance relative to unaided practice. In the second experiment, merely seeing a high-quality AI example also improved performance, with no additional advantage from editing it. https://arxiv.org/abs/2502.02880

**Interpretation:** The evidence does not support either “AI always deskills” or “AI always teaches.” Outcomes vary with task, intervention, cognitive offloading, examples, scaffolding, practice and the transfer test. HCT must record what kind of help was delivered and how much independent reasoning preceded it.

### Protocol refinements justified by this evidence

1. Preserve the four proposed arms: HUMAN_ONLY, OPEN_AI, THINK_FIRST_AI and LCI.
2. Implement THINK_FIRST_AI to match the published self-generation-then-AI-development mechanism as closely as possible; otherwise HCT is not a meaningful replication/extension.
3. In LCI, prefer calibrated questions, contrastive alternatives, critique, analogical prompts and evidence checks before direct answer substitution. Keep direct generation available when the user explicitly requests it, but record it as a different assistance mode.
4. Log assistance exposure: request count, response type, direct-answer vs. scaffold vs. critique, timing, and whether the human made an independent attempt first. Do not interpret raw usage count as learning or dependency by itself.
5. Measure persistence, independent effort, confidence calibration and delayed unaided performance in addition to final artifact scores.
6. Include more than one transfer distance: near transfer within the trained domain, far transfer to a structurally different task, and delayed retention. Keep near/far transfer results separate.
7. Model baseline skill and change separately. A latent ability approach may be appropriate where task sets contain enough calibrated items; otherwise use a preregistered baseline-adjusted model and report reliability.

### Benchmark counting/version caveats

- The AGC-Bench July 2026 paper reports a first release of **78 datasets** across six domains. The HAI3C project overview currently summarizes **67 benchmarks** and 83 models. These may refer to distinct benchmark/dataset counting units or release snapshots; comparisons must pin the paper, dataset commit and evaluation harness rather than treat the counts as interchangeable.
  - Paper: https://arxiv.org/abs/2607.01152
  - HAI3C overview: https://hai3c.org/
- The HCB paper abstract describes around **15,000 professional judgments**, while the public dataset release page currently enumerates 95 prompts, 380 model outputs, 13 models, 31 evaluators, 3,174 pairwise comparisons, 2,116 scalar-rating rows and 2,247 qualitative-feedback rows. The dataset release notes explicitly say the study is focused, does not control raw model capability or nondeterminism, and uses a modest evaluator pool. Use the row-level published release counts and pin the dataset revision when reproducing a particular analysis; do not repeat a single total without explaining its counting unit.
  - Paper: https://arxiv.org/abs/2606.30561
  - Dataset card: https://huggingface.co/datasets/contralabs/HumanCreativityBenchmark
  - Dataset release notes: https://contralabs.com/research/human-creativity-benchmark-dataset

### HAI3C and industry status

HAI3C describes a closed-beta brainstorm arena and says a public co-creativity benchmark focused on human share of outcome is a next step. It explicitly invites collaboration rather than parallel efforts. Treat it as a potential research collaborator and an evolving comparator, not as an already-public benchmark with fixed leaderboard semantics.

- https://hai3c.org/
- https://hai3c.org/science/
- https://hai3c.org/practice/

Adobe's November 10, 2026 announcements describe expanded Creative Agent workflows, model selection and plan approval, Firefly Design/Graph, and local MCP integrations previewed for Creative Cloud tools. These are the relevant current production-workflow comparators. They demonstrate why LCI should not compete on editing convenience alone. HCT must compare end-to-end workflows at matched model/tool/compute budgets, while the distinctive outcome remains human capability after assistance is withdrawn.

- https://news.adobe.com/news/2026/11/adobe-firefly-expands
- https://news.adobe.com/news/2026/11/adobe-transforms-creative-cloud-tools
- https://news.adobe.com/news/2026/11/adobe-powers-new-era-of-creativity

### Confirmatory power and feasibility

The proposed targets are statistically demanding. Under a simple independent two-group t-test approximation, detecting a standardized difference of d=0.20 with 90% power requires approximately 527 participants per arm at two-sided alpha=.05, or 622 per arm at alpha=.025. Testing a 0.10-SD non-inferiority margin with one-sided alpha=.025 and 90% power requires approximately 2,103 participants per arm when the true group difference is zero. These are illustrative calculations, not a final power analysis; repeated baseline measures may improve precision, while attrition, team clustering, rater/task dependence and measurement error may increase sample needs.

This motivates one primary confirmatory contrast (LCI vs. THINK_FIRST_AI), with a preregistered hierarchical sequence for secondary arms. Keep the 0.10-SD diversity margin provisional and do not claim diversity non-inferiority unless that estimand is adequately powered. A small usability pilot cannot establish small-effect efficacy or population-level diversity preservation.
