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
