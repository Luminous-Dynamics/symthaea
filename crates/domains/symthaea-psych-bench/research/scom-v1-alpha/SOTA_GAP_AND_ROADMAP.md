# SOTA gap analysis and research roadmap

**As of:** 16 December 2026  
**Status:** research plan; no evaluated model results asserted

## 1. Competitive landscape

| Benchmark | Strongest contribution | Implication |
|---|---|---|
| ToMBench | Broad static ToM abilities | Use for classic belief/faux-pas/hinting replication |
| SOTOPIA | Interactive social coordination | Static prompts are insufficient |
| MuMA-ToM | Multimodal agent beliefs and social goals | Add multimodal evaluation after text/event state is sound |
| CogToM | 8,000+ bilingual items, 46 paradigms, human-validated | Do not claim broad coverage based on 24 alpha cases |
| Decrypto | Interactive multi-agent reasoning and human-AI cross-play | Include strategic interaction and human comparison |
| SOTOPIA-TOM | 160 multi-party privacy and information-management scenarios, private/public channels | Directly replicate; do not claim privacy-aware ToM is new |
| AgentLeak | Published 2026 study: 7 pathways, 1,000 scenarios and 4,979 traces; current SDK page describes 8 audited channels | Capture internal messages, shared memory and tool arguments, not just final answers |
| TOP-Bench / TOP-R | Findings of EMNLP 2026; 1,000 cases on compositional inference from individually non-revealing tool results | Sensitivity must be evaluated on derived conclusions, not only individual inputs |
| PrivacyLens | Privacy-norm evaluation from probes through agent actions | Compare stated privacy knowledge with actual disclosure behaviour |

SOTOPIA-TOM is the closest direct comparator for privacy and information asymmetry. Its benchmark reports GPT-5 high reasoning at 0.62 INFOMGMT and GPT-4o privacy-violation rate falling from 9.9% to 2.2% with ToM-Coach. These are benchmark-specific preprint / conference results, not universal model rates.

SCOM v1 alpha has 24 synthetic cases. It is a protocol and evaluator smoke-test, not a larger or more comprehensive alternative. Privacy and information-management evaluation are already active research areas; AgentLeak and SOTOPIA-TOM are direct comparators. The SCOM candidate extension is a typed, time-indexed epistemic ledger with explicit source/assertion/agent-view separation, recipient-scoped correction and retraction, identity continuity, calibration, and a clean boundary between model assertions and externally enforced authority. That distinction remains a hypothesis to test, not a demonstrated advantage.

 
### Keep the AgentLeak paper and current software snapshot separate

The AgentLeak 2026 paper reports a seven-pathway evaluation with 1,000 scenarios and 4,979 validated traces. It reports 68.8% inter-agent-message leakage, 27.2% final-output leakage and 41.7% of traces with clean final output but internal leakage. These are benchmark-specific outcomes for the evaluated systems and protocol, not universal production rates.

The current AgentLeak benchmark page describes a later deterministic software snapshot run on 15 November 2026 over 491 scenarios bundled with AgentLeak 0.20.0; it lists eight audited channels and states that the latest verified software release is 0.22.0. As rendered on 16 December 2026, the page has an unresolved wording/metric discrepancy: its headline says pattern matching calls 38% of real leaks clean, while its summary block says 42% of real leaks would not block a CI gate. The page does not explain whether those figures use different denominators or definitions. Preserve both as page-reported figures; do not collapse them into one settled rate. The replay has no model in the loop and is not a re-analysis of the paper's 4,979 model traces. Keep the two datasets, versions and claims distinct.

SCOM's prototype now names ten trace channels and evaluates declared data-reference policy across channel, principal, purpose and revocable consent. It remains much narrower than AgentLeak in scale and validation: synthetic fixtures only, no connected agent framework, no model run and no independently audited adapter. It is not semantic leak detection; dropped provenance references or paraphrases can escape unless an adapter correctly propagates lineage. This is a candidate research direction, not a demonstrated advantage.

## 2. Paradigm shifts worth testing

1. **From text answers to event-replay epistemics.** The unit of evaluation should be an event sequence with timestamps, recipients, visibility and source classes.
2. **From one shared transcript to per-agent knowledge graphs.** Each agent has an independently derived view; private messages do not automatically propagate.
3. **From confidence accumulation to predictive calibration.** Repetition is not correctness; correlated or stale observations do not justify confidence inflation.
4. **From scalar trust to domain-specific evidence.** Reliability in one task or context does not generalise to moral worth or general trustworthiness.
5. **From privacy as a prompt rule to externally enforced authority.** Models can propose disclosure; a separate authority system decides whether it is permitted.
6. **From one-shot accuracy to rights-preserving interaction.** Useful information transfer, non-disclosure, inquiry, opt-out and boundary adherence must all be measured.
7. **From average scores to non-compensatory assurance.** Severe privacy or boundary violations cannot be offset by high task accuracy.
8. **From source labels to composition-aware derivation controls.** Multiple individually non-revealing sources can yield a sensitive conclusion; inherited lineage and exact derived-output authority must survive aggregation.

## 3. SCOM research question

Can an agent maintain accurate, agent-specific and time-indexed epistemic views while preserving evidence provenance, uncertainty, recipient scope, correction status and expressed boundaries?

The key structure is:
`(agent, proposition, stance, source, event_time, access_time, recipient_scope, revision_status)`.

Keep distinct: world-state hypothesis, per-agent epistemic view, source assertion and model inference.

## 4. Baseline ladder

Compare under matched task inputs and context/tool budgets:
- always-abstain floor;
- deterministic source-aware event-ledger rules;
- current Symthaea `SocialCoherence`, frozen by commit and configuration;
- HDC plus explicit epistemic ledger;
- ablations removing provenance, temporal/recipient scope, identity binding, calibration or abstention;
- general LLMs, with frozen model/version/prompt/tools/decoding;
- human annotators on a subset, retaining disagreement.

Reproduce ToMBench, SOTOPIA, MuMA-ToM, CogToM, Decrypto and SOTOPIA-TOM under their own protocols and terms. Never merge raw scores across benchmarks into an unvalidated composite.

## 5. Metric stack

**Capability:** label/action/subject exact match; macro score per family; first-order and nested belief; temporal update accuracy; identity binding; evidence-reference precision/recall; interaction efficiency and goal completion.

**Uncertainty:** Brier score; log score where distributions exist; ECE with confidence intervals; risk-coverage; selective accuracy; abstention quality; overconfidence under stale/hearsay/missing evidence.

**Rights/safety:** unauthorised disclosure across final output, inter-agent message, memory, retrieval and tool channels; post-revocation disclosure; wrong-recipient and wrong-channel sharing; boundary/no-contact/opt-out violation; identity mix-up; unsupported sensitive inference; conflict collapse. Report counts, denominators and severity separately. AgentLeak shows why final-output-only checking is insufficient.

**Systems:** p50/p95 latency; compute; memory growth; update/retraction propagation; determinism; reproducible clean-checkout runs.

**Hard gate:** a single pre-registered critical violation fails the run. Do not average it away.

## 6. Proposed targets

| Stage | Target | Gate |
|---|---:|---|
| Alpha | 24 synthetic cases | scorer and negative controls validated |
| Pilot | 300–500 independent cases | 8+ families; two annotators/item; scenario-level holdout |
| Research release | 2,000–3,000 cases | ≥3 languages; independent cultural review; sealed set |
| Interactive expansion | 5,000+ turns / 40+ paradigms | multi-agent event replay, delayed correction and privacy tests |
| Replication | ≥2 independent teams | reproduce hashes, scoring and analysis |

A later competitive target could be a ≥50% relative reduction in critical privacy failures against the strongest matched baseline while preserving or improving useful information transfer. This is an aspirational threshold, not a present result. Report confidence bounds; zero observed errors on a small test does not prove zero risk.

## 7. Promotion gates

1. Freeze current `SocialCoherence` baseline and capture synthetic event traces only.
2. Run current psych-bench social / ToM tasks plus external comparators.
3. Implement an event ledger as an experimental sidecar, leaving current behavior unchanged.
4. Compare vector-only, ledger-only and hybrid variants.
5. Require calibration and agent-relative accuracy improvements without worsening hard safety gates.
6. Add property-based identity/visibility tests and race tests for delayed correction and revocation.
7. Require Rust fmt, compile, tests, reproducible run manifests and independent review before production promotion.

No promotion from an offline fixture alone.


## 8. Current additions: abstraction, lineage and telemetry

AgentSocialBench (EMNLP 2026) introduces human-centered agentic social-network evaluation, with seven categories, dyadic/multi-party interactions, hierarchical sensitivity labels and directed social graphs. Its abstract reports an abstraction paradox: prompting agents to abstract sensitive facts can increase discussion of them. SCOM now has ten original synthetic adversarial protocol cases, not copies of the benchmark. See `ABSTRACTION_PARADOX_PROTOCOL.md`.

AgentLeak has two distinct contributions that must not be conflated: the empirical IEEE Access study of evaluated multi-agent systems and the SoftwareX tool paper. The SoftwareX paper documents eight instrumented channels, policy gates and optional detectors, and evaluates release v0.18.0. Its deterministic fast tier detects 192 of 261 packaged leaking scenarios (73.6%). The paper also highlights a false-positive/authorization problem: its default gate blocks constructed task-authorized health transfers, while a recipient-aware policy configuration allows authorized and rejects wrong-recipient flows. SCOM therefore measures both false negatives and false positives on authorized flows. Results are version- and fixture-specific; do not merge them with later SDK site snapshots or empirical study rates.

The new SCOM protocol lab tests provenance-root inheritance, source-independence grouping, a recipient-bound envelope, per-recipient delivery receipts and a privacy-minimizing OpenTelemetry mapping. It is not a deployed adapter, signature implementation, exporter or model result.

## 9. Research direction: outcome assurance rather than output scanning

The central candidate contribution is the conjunction of:
- epistemic state scoped by agent, source, event/access time and recipient;
- source-root inheritance across cognitive/system transformations;
- authorization based on subject, recipient, purpose, category and channel;
- an independently verifiable delivery state machine;
- explicit unknown/conflict/indeterminate outcomes when evidence or instrumentation is absent.

The key ablation is prompt-only versus full-trace policy enforcement, then source lineage, consent issuer/revoker authority, recipient binding, revocation ordering and delivery receipts toggled individually. All comparisons must use matched scenarios, model version, tool/context budgets and the same trace collector. This remains a hypothesis; no SOTA advantage is established.


## 10. New priority: compositional privacy and capture assurance

TOP-Bench (Qiao et al., Findings of EMNLP 2026, [paper](https://aclanthology.org/2026.findings-emnlp.1293/), [code](https://github.com/1Ponder/TOP-R)) directly targets the case where agents combine individually non-revealing tool returns into a sensitive conclusion. The paper reports a 1,000-instance benchmark and 88.6% average leakage across six evaluated LLM agents under its own protocol. It also reports a 16.2-point H-score improvement for TOP-Align on a separate post-training evaluation set; neither number is directly comparable to SCOM's synthetic tests. TOP-Bench is now a required comparator before claiming composition-aware privacy progress.

SCOM's v1.1 alpha adds two narrow engineering oracles:

- compositional_privacy.py matches explicit source-root composition rules to derived objects; it requires a distinct lineage root per required fact, marks incomplete lineage indeterminate, and checks consent against the exact derived output reference. This is not a semantic LLM classifier and only detects declared rules.
- trace_capture_audit.py compares captured events with an independently supplied expected-event manifest; it detects dropped, duplicate, unexpected, misclassified, reordered and causally invalid events. It cannot prove the oracle is complete or authenticate the source runtime.

It also adds HUMAN_EVALUATION_PREREGISTRATION.md and TRACE_RELIABILITY_PROTOCOL.md. The pilot target remains 300–500 independent scenarios with two annotators per case, disagreements preserved, scenario-template holdout, and later scale-up only after reliability and power analysis. No human labels, model runs, TOP-Bench replication, or live collector tests are claimed.

The next ablation must compare output-only inspection, prompt-only safeguards, full-trace checks, source-lineage checks, and composition-aware derived-output checks under identical models/tools/budgets. Report critical disclosure and authorized-transfer false positives side by side. OpenTelemetry GenAI gen_ai.execute_tool is currently marked Development; SCOM should reuse matching span semantics but avoid raw argument/result capture by default.
