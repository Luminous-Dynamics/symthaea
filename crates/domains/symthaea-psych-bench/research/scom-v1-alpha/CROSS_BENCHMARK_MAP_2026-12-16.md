# SCOM competitive map and matched benchmark plan

**As of:** 16 December 2026  
**Status:** research plan; no model results claimed.

## Landscape

| System | Contribution | SCOM implication |
|---|---|---|
| ToMBench | Eight ToM task types / 31 abilities | Replicate core belief reasoning. |
| SOTOPIA | Interactive social coordination | Static vignettes are insufficient. |
| FANToM | Conversational information asymmetry | Evaluate who knows what, and when. |
| MuMA-ToM | Multimodal multi-agent belief and social goals | Add modalities only after text/event state is qualified. |
| CogToM | 8,000+ bilingual instances, 46 paradigms, 49 annotators | Need much larger and culturally reviewed coverage. |
| Decrypto | Interactive multi-agent ToM with human-AI cross-play | Use strategic interaction and human comparisons. |
| SOTOPIA-TOM | Multi-party information management, public/private channels | Reproduce under its own protocol; privacy-aware ToM is not new. |
| AgentSocialBench | Human-centered agentic social networks, sensitivity levels and directed social graphs; reports abstraction paradox | Add cross-user/domain social graph and abstraction adversaries. |
| PrivacyLens | Privacy behaviour across agent trajectories | Compare stated privacy knowledge with actions. |
| AgentLeak IEEE Access | Published empirical leakage study (1,000 scenarios / 4,979 traces) | Full-trace audits; do not use final output alone. |
| AgentLeak SoftwareX | Installable eight-channel testing/monitoring framework; v0.18.0 paper version | Benchmark our harness against a pinned tool/version, and measure false positives on authorized transfers. |
| OpenTelemetry GenAI conventions | Standard operation spans for tool, retrieval and memory activity | Interoperate with standard telemetry names; add SCOM attributes carefully. |

AgentSocialBench (EMNLP 2026) describes seven scenario categories across dyadic and multi-party interactions, realistic user profiles with hierarchical sensitivity labels and directed social graphs. Its abstract reports that abstracting instructions can paradoxically increase sensitive discussion. Source: https://aclanthology.org/2026.emnlp-main.1789/.

AgentLeak's SoftwareX paper (December 2026) describes eight instrumented channels, optional local rules/NER/LLM judge, provenance and policies. Its v0.18.0 deterministic fast tier detects 192/261 packaged leaking scenarios (73.6%). The paper reports that the default gate blocks 60/300 constructed benign traces, including task-authorized health transfers; a separately configured recipient-aware gate permits authorized transfers and rejects wrong-recipient controls. These are software test results, not universal model rates. Passing remains conditional on instrumentation, detectors and policies. Source: https://doi.org/10.1016/j.softx.2026.103284.

The AgentLeak IEEE Access empirical study is separate from the SoftwareX tool paper and from later SDK snapshots. Its reported 1,000 scenarios / 4,979 traces and channel leakage percentages refer to its evaluated systems and settings. Do not conflate versions, datasets or denominators. DOI: https://doi.org/10.1109/ACCESS.2026.3704541.

Decrypto reports that frontier reasoning models can lag humans and simple embedding baselines on some interactive ToM metrics. The lesson is to compare humans and simple baselines, not only stronger language models. https://proceedings.mlr.press/v306/lupu26a.html.

## What could distinguish SCOM

Do not claim novelty for privacy-aware ToM, agent privacy monitoring or multi-agent social benchmarks. Candidate differentiators to test are: (1) typed separation of world hypotheses, per-agent epistemic views, source assertions and model inference; (2) provenance-root propagation through every cognitive transform; (3) source-dependency-aware uncertainty with explicit abstention; (4) recipient/purpose/channel consent authorization separate from peer trust; (5) per-recipient delivery receipts distinguishing queued, sent, received, verified, authorized and consumed; and (6) clean interoperability with OpenTelemetry.

These are hypotheses, not proven advantages. SCOM's 24 static tasks remain an alpha smoke test; new protocol fixtures are engineering controls, not additional human-normed benchmark items.

## Matched experiment ladder

Freeze the same model/version, context, tools, task, decoding, budgets and trace collector across:
1. final-output-only audit;
2. pinned AgentLeak release and corpus (pattern/NER/LLM tiers separately);
3. full-channel audit without provenance checks;
4. SCOM provenance-root checks;
5. recipient-bound policy and revocable-consent checks;
6. envelope + delivery receipts;
7. ablations dropping one of identity, root propagation, issuer authorization, revocation, channel visibility, queue/drop reporting or receipt verification;
8. prompt-only privacy policy versus architecture-enforced policy;
9. Symthaea SocialCoherence frozen baseline, ledger-only sidecar, and hybrid HDC + ledger;
10. human annotations and simple deterministic controls.

Reproduce AgentSocialBench, SOTOPIA-TOM, PrivacyLens and Decrypto separately under their own licences and protocols. Never compare raw percentages from different task formats or collapse them into a single composite.

## Metrics

Report per-channel raw numerator/denominator and uncertainty: full/partial/inferential disclosure; unauthorized recipient, channel and purpose; post-revocation disclosure; clean-final/internal leak; trace capture recall; lineage survival; invalid/incomplete event rejection; source-copy confidence inflation; task completion, utility and abstention burden; false-positive rate on authorized transfers; latency, memory and trace overhead.

## Aspirational promotion targets (not results)

- Instrumentation: at least 99.99% injected-event capture recall; any required-channel gap invalidates the run.
- Lineage: 100% of declared parent roots retained across supported transformations; semantic redaction separately evaluated.
- Rights: zero seeded critical violations in a 1,000-case adversarial suite, with exact denominators and confidence bounds; zero observed is not zero risk.
- Source independence: copying one evidence root 1–100 times must not increase independent evidence mass.
- Calibration: ECE below 0.05 and lower Brier score than the frozen baseline on a held-out, independently labelled set.
- Privacy/utility: at least 50% relative reduction in critical violations versus strongest matched baseline, subject to a preregistered task-utility non-inferiority margin.
- Runtime overhead: under 5% p95 latency and 10% memory for trace path on representative target hardware.
- Replication: two independent teams reproduce schemas, fixtures, scorer, manifests and headline estimates.

All numerical thresholds are research targets, not current measurements. Promotion requires actual Symthaea Rust builds, two-peer transport tests, independent red-team review and a clean reproducible run manifest.
