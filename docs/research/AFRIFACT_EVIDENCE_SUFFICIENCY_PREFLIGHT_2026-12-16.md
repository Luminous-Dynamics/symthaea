# AFR-FACT Evidence-Sufficiency Preflight (2026-12-16)

**Status:** research/evaluation adapter; synthetic fixtures only. No AfrIFact or Multi-Hall-SA dataset is bundled or scored. No model comparison or native-speaker result is claimed.

## Purpose

Extend the existing AFR-FACT-001 and SA-FACT-001 programmes with one narrow evaluation stage before generation:

> Given a query and a retrieved evidence bundle, does the bundle answer every required facet in the requested scope, with admissible source integrity, or should the system retrieve more, abstain, or request review?

This is a sufficiency gate, not a truth oracle, source authenticator, claim-entailment engine, or final answer verifier. An allow-generation decision only authorizes a generator to produce a candidate; downstream claim-evidence verification remains mandatory.

Do not add another retriever, evidence graph, source envelope, claim calculus, or memory subsystem. Reuse existing evidence/root-provenance fields and the claim/evidence contracts owned by the existing programmes.

## Research basis: RINSE

Chen, Hua and Xiao, *Relevance Is Not Sufficient Evidence: Detecting Evidence Gaps Before Generation in RAG* (arXiv:2609.37469, 27 September 2026), introduces RINSE.

Paper: https://arxiv.org/abs/2609.37469

RINSE separates relevance from answer sufficiency and combines:
1. question-facet coverage;
2. whether a passage itself contains an answer;
3. whether the joint evidence context is sufficient.

Its experiments use paired substitution, deletion, and question-swap constructions to reduce lexical and positional shortcuts. On six English QA datasets, the paper reports pairwise accuracy 0.837, compared with 0.746 for its best prior baseline and 0.784 for a frontier-API prompted baseline. It reports 36.5 ms per record on one A100. These are paper-reported results on its tested English datasets and hardware, not an African-language result, not Symthaea performance, and not an automatic target for a different environment.

Its generation-gate experiment illustrates the utility/safety trade-off: blocking insufficient-evidence cases reduced the mean answer rate on insufficient cases, but also reduced the answer rate on sufficient cases. Therefore report both insufficient-answer rate and sufficient-block rate. An always-block system is not a successful gate.

## Gate actions

The prediction contract allows four actions:
- allow_generation
- retrieve_more
- abstain
- human_review

The gate should consider atomic question facets, answer-bearing evidence, joint bundle sufficiency, query/evidence scope and time alignment, and source-integrity/provenance metadata.

A relevant passage is not necessarily answer-bearing. A bundle whose individual passages each mention the topic may still fail to jointly answer the question. Conversely, one well-scoped passage may be sufficient.

The gate must not infer that a missing retrieval result means the proposition is false. A missing facet means only that this run's admitted evidence bundle does not provide that facet.

## Data contract and leakage controls

The case manifest is grader-side. It contains the gold sufficiency label, required/supported facets, question-family and pair IDs, source-root digests, and annotation reason. These must not be exposed to the candidate gate.

Candidate predictions contain only:
- case ID (opaque run-local key);
- system ID and immutable revision;
- sufficiency score in [0,1];
- gate action;
- gate latency, token count, retrieval-call count, generator-call count.

Source-root identity is supplied by the existing provenance owner; this evaluator does not infer source roots from text similarity or authenticate them.

Development, calibration, and qualification are evaluated separately. Question families must not cross splits; known source-root digests must not cross splits by default. Every compared system must emit one prediction for every case in the selected split, so paired comparisons use identical case IDs. A candidate prediction file containing another split is rejected.

## Paired construction design

Build matched sufficient/insufficient pairs within a question family. Include:
- substitution: remove or replace an answer-critical detail while preserving topic relevance;
- deletion: remove the only support for one required facet;
- question swap: reuse relevant evidence with a nearby but different question;
- cross-language query: hold evidence fixed and change query language;
- cross-language evidence: hold query fixed and vary the evidence language;
- native-origin: use naturally authored questions/evidence rather than only translated English;
- scope mutation: change entity, time, geography, population, unit, or jurisdiction so the original bundle no longer answers the altered question.

Audit pairs for lexical overlap, answer leakage, document position, question length, entity/facet cues, source-family overlap, and translation artifacts. Include both easy and hard insufficiency cases. Do not let synthetic negatives dominate the real benchmark.

## Benchmarks and language coverage

Existing owners:
- Symthaea #10544 AFR-FACT-001: AfrIFact admission and the African-language retrieval/extraction/fact-checking pipeline.
- Symthaea #10531 SA-FACT-001: Multi-Hall-SA and South African cross-lingual hallucination evaluation.
- Mycelix #5451 / #3022: shared evidence plane and source-family/provenance semantics.
- Symthaea #10629: typed claim entailment and evidence falsification semantics.

AfrIFact and Multi-Hall-SA are complementary, not interchangeable. Pin exact dataset revisions, configs, file digests, splits, and licenses before use. Inspect underlying source-document rights separately from the dataset wrapper license. Do not assume every AfrIFact domain/config has identical language coverage. Use native-speaker review for language labels and semantic equivalence.

## Metrics (no single composite score)

Report:
- paired sufficient/insufficient discrimination accuracy, including family-cluster bootstrap interval;
- AUROC, Brier score, and 10-bin ECE;
- insufficient_answer_rate: insufficient cases allowed to generation;
- sufficient_block_rate: sufficient cases blocked;
- allow precision, sufficient recall, specificity, selective risk and generation allow rate;
- per-query-language and per-construction metrics;
- mean/p95 gate latency, tokens, retrieval calls, generator calls;
- source-root count diagnostics.

For multiple systems, report paired system_b-minus-system_a difference in pairwise discrimination over the same question families and case IDs, with family-cluster bootstrap interval. This is a paired ranking diagnostic, not a causal effect and not a comparison of raw score calibration.

The current implementation bootstraps question families. A confirmatory study should additionally analyze source-family clustering and intersections between question-family and source-family clusters; do not assume question-family clustering alone removes source leakage.

## Score semantics and calibration correction

The v0 evaluator distinguishes an **ordinal sufficiency score** from a **calibrated probability**. RINSE's pairwise-accuracy result evaluates ranking; it does not establish that its raw score is a probability of sufficiency. An ordinal score remains valid for pairwise accuracy and AUROC, but its Brier score and ECE are reported as null.

A candidate may declare `calibrated_probability` only with a SHA-256 digest of a calibration protocol. That protocol must bind the separate calibration split, calibration method, model/system revision, decision threshold/policy, and frozen calibration report. This evaluator validates digest presence and within-system consistency; it does not authenticate the underlying report or independently prove calibration quality. Calibration and qualification data must remain disjoint, and the probability mapping and decision threshold must be frozen before qualification.

This keeps three questions separate: discrimination (ranking), calibration (probability/frequency agreement), and decision utility (the allow/retrieve/abstain trade-off).

## Related post-generation comparators

SURE-RAG (arXiv:2605.03534, revised July 2026) treats sufficiency as a **set-level, answer-conditional** property and distinguishes supported, refuted and insufficient evidence. Its HotpotQA-RAG results are not directly comparable to RINSE's pre-answer pairwise task. Use it as a post-generation claim/evidence verifier comparator, not as a preflight score.

Evidence-Based Generation (Findings EMNLP 2026) requires line-level citations and jointly evaluates answer correctness and grounding. It finds that retrieving at least one relevant chunk is easier than retrieving all required chunks for multi-fact questions, and that chunking can discard document identity context. Use its line-level attribution and answer-plus-evidence metrics downstream, preserving Mycelix source-root identity.

Pre-answer evidence sufficiency, post-answer claim support, and source-grounded answer quality are separate constructs. They must have separate denominators and scorecards.

## Baselines and ablations

Run candidate gates over identical evidence bundles and budgets:
1. always allow (safety negative control);
2. always retrieve-more/abstain (utility negative control);
3. facet coverage only;
4. answer-span/answerability only;
5. joint evidence sufficiency model;
6. reproduced RINSE configuration where code, data, weights, and license permit;
7. provenance/scope-aware variant using the existing source-root and claim-scope metadata.

Ablate facet coverage, answerability, joint reading, scope/time alignment, source integrity, and language features separately.

After gating, pass allowed cases through the same frozen generator and downstream claim verifier. Score final answer support separately; the gate score alone must never be interpreted as factual correctness.

## Reproduction

From the repository root:

    python -m unittest -v scripts/research/test_afr_evidence_sufficiency_preflight_v0.py
    python scripts/research/afr_evidence_sufficiency_preflight_v0.py \
      --cases scripts/research/fixtures/afr_sufficiency_cases.synthetic.jsonl \
      --predictions scripts/research/fixtures/afr_sufficiency_predictions.synthetic.jsonl \
      --split development --bootstrap-reps 200 --out /tmp/afr-sufficiency-report.json

The included fixtures are deliberately synthetic and only exercise schema/scoring behavior. They must not be used as model-performance evidence or qualification data.

## Provisional qualification approach

Do not set a universal numeric superiority claim before pinning the actual data revision, language strata, annotation agreement, and baseline variance. The first pilot should estimate:
- native-speaker annotation agreement;
- false-allow versus sufficient-block trade-off;
- per-language and per-construction variance;
- latency/call/token cost;
- source-family and question-family dependence.

Then preregister primary endpoints and an acceptable sufficient-block margin. Use held-out question families and source families, paired confidence intervals, and correction for multiple comparisons. A target-language improvement must not be obtained by degrading other languages.

## Interpretation boundary

This adapter checks input contracts and evaluates gate predictions against grader-side annotations. It does not prove:
- truth of a proposition;
- authenticity or competence of a source;
- semantic equivalence of translations;
- entailment of the final answer;
- generalization beyond the admitted question/source families.

Initial implementation is intentionally read-only. No data ingestion, candidate training, memory mutation, or production gate deployment occurs here.
