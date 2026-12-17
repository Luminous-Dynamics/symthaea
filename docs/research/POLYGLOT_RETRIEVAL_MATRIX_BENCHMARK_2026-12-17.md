# Polyglot Retrieval Matrix v0.1 — cross-language answer-critical evidence evaluation

**Status:** read-only evaluation adapter and synthetic fixtures. No model, dataset or production retriever was run.

## Why this benchmark exists

The existing Multi-Hall-SA Rust scorer (Symthaea PR #10549) evaluates hallucination detection on English, isiZulu, isiXhosa, Sepedi and Sesotho. That is downstream of retrieval: it asks whether a presented statement is factual or hallucinated. It does not measure whether the retrieval stack can find the decisive evidence when the query and source languages differ.

This benchmark measures *retrieval-side availability of answer-critical evidence*. It does not duplicate:
- AFR-FACT-001 (#10544) retrieval/extraction/fact-checking ownership;
- SA-FACT-001 (#10531) and its Multi-Hall-SA scorer;
- PR #14473 pre-generation evidence sufficiency;
- #11108/#11125 claim-obligation-directed acquisition;
- #10629 typed claim verification;
- Mycelix canonical source identity and provenance.

The scorer consumes canonical source IDs and source-root digests from existing provenance owners. It does not mint or authenticate them.

## Data coverage and admission

### AfrIFact
The public Hugging Face card \`masakhane/AfrIFact\` documents English plus ten African languages: Amharic, Hausa, Igbo, Oromo, Shona, Swahili, Twi, Wolof, Yoruba and isiZulu. The \`health\` configuration is parallel; culture/news materials are organized in language-specific configurations. The paper describes cross-lingual retrieval difficulty and lower performance on healthcare retrieval than culture/news in its experiments.

The dataset README's code examples have also used a different repository identifier (\`israel/AfrIFact\`). Before ingestion, resolve the canonical repository, immutable commit SHA, configuration names, split manifests and exact file digests. Check wrapper license and original source-document rights separately.

**Coverage correction:** AfrIFact overlaps Multi-Hall-SA's four target South African languages primarily through isiZulu. It does not independently provide equivalent direct coverage for isiXhosa, Sepedi and Sesotho.

Sources: https://huggingface.co/datasets/masakhane/AfrIFact ; https://aclanthology.org/2026.emnlp-main.133/ ; https://openreview.net/pdf?id=T2yd7Xxlfb

### Multi-Hall-SA
Multi-Hall-SA documents English, isiZulu, isiXhosa, Sepedi and Sesotho, and targets temporal, entity, numerical and location hallucination errors. Its current dataset card reports 11,373 rows and CC BY 4.0. The existing Symthaea Rust scorer in PR #10549 already validates the paired statement views and bootstraps by source-document \`file_id\`; this retrieval benchmark does not replace it.

Sources: https://huggingface.co/datasets/sello-ralethe/Multi-Hall-SA ; https://aclanthology.org/2026.findings-eacl.330/

## Experimental design

Each grader-side case binds:
- semantic-family ID and split;
- construction and contrast-group ID;
- query language(s), monolingual/code-switched mode, query semantic identity;
- evidence bundle/equivalence identity;
- gold sources with source ID, source-root SHA-256, source language, relevance grade, answer-critical flag and origin type;
- independent human-adjudication status, reviewer count and protocol digest.

Two controlled language interventions are supported:

1. **Query-language swap:** hold semantic question, evidence bundle, gold source IDs/root/languages/relevance, scope and corpus snapshot fixed. Only the query language changes.
2. **Evidence-language swap:** hold query semantics and query language fixed while using human-adjudicated equivalent evidence in another language. Machine-translated-but-unreviewed equivalence is rejected.

Native-origin cases and code-switched queries remain separate strata. Query-language and evidence-language contrasts are not assumed equivalent merely because embeddings are similar.

Splits are disjoint by semantic family and source-root digest. At least two human adjudicators and a frozen annotation-protocol digest are required. Candidate systems only receive query/corpus; grader-only source labels, family IDs, split IDs and root clusters are not exposed.

## Metrics — do not collapse into one score

For each k (default 1, 5, 10):

- answer-critical source Recall@k;
- answer-critical source-root Recall@k, so mirrors/translations cannot inflate independent-root coverage;
- relevant-source Recall@k and graded nDCG@k;
- MRR-critical@k;
- non-query-language critical source recall;
- query-language alignment (diagnostic only; never an objective by itself);
- critical/relevant evidence-language coverage;
- duplicate-root rate and unique-root fraction;
- per-query-language and per-critical-evidence-language slices;
- full query-language × evidence-language matrix cells;
- macro and worst-language critical-root recall;
- query/evidence language swap ranges in recall and nDCG;
- latency, evidence tokens, retrieval calls.

Per-critical-evidence-language slices restrict both retrieved hits and the gold denominator to answer-critical sources in that language. This avoids selecting cases containing a language but accidentally scoring against the entire multilingual evidence set.

The evaluator clusters cases by connected components induced by shared semantic-family IDs **or** shared source-root digests. Confidence intervals are withheld by default until at least 30 independent question/source clusters are available. Small synthetic fixtures produce descriptive results only.

## Baselines

Under the same corpus revision, evidence token cap, result cap, retrieval-call cap and latency budget:

1. BM25 / lexical retrieval in query language.
2. Pinned multilingual dense retrieval.
3. Hybrid lexical+dense retrieval.
4. Query translation / English-pivot retrieval.
5. Same-language-only retrieval.
6. Standard reranker.
7. LAURA utility-aligned multilingual reranking where its artefacts and language coverage permit reproduction.
8. DELTA language-preference-guided fusion where reproducible.
9. Symthaea/Mycelix provenance-aware ranking using existing source-root metadata.

Report no-retrieval and oracle-source upper bounds separately. Do not give translation baselines more evidence tokens or a different corpus snapshot.

Research comparisons:
- LAURA, ACL 2026: https://aclanthology.org/2026.acl-long.338/
- DELTA, Findings ACL 2026: https://aclanthology.org/2026.findings-acl.1353/
- The Language of Evidence, Findings EMNLP 2026: https://aclanthology.org/2026.emnlp-main.1830/

These studies identify query/document language preference and code-switching trade-offs. They do not provide a single comparable score for this benchmark.

## Falsification criteria

The retrieval hypothesis fails if:
- query-language changes suppress the same answer-critical evidence with evidence held fixed;
- non-query-language decisive sources are systematically ranked below same-language distractors;
- source mirrors or translated copies inflate independent-root recall;
- code-switching improves language alignment but reduces answer-critical bilingual coverage;
- a small cross-language gap is achieved by degrading every language;
- gold source identities, relevance labels or held-out family labels leak to a candidate retriever.

## Integration

- #10544 owns AfrIFact admission and retrieval/extraction/fact checking.
- #10531 and PR #10549 own Multi-Hall-SA.
- Mycelix #3022/#5451/#10410 own canonical source identity and lineage semantics.
- PR #14473 owns pre-generation sufficiency.
- #11108/#11125 own obligation-directed acquisition.
- #10629 owns post-generation claim/evidence verification.

The evaluator is a grader-side adapter only. It does not create another retriever, source graph, receipt, claim calculus or acquisition planner.

## Qualification targets (prospective)

After exact data revisions, annotation agreement, language strata and baseline variance are established, preregister:
- a positive paired improvement in answer-critical source-root Recall@k versus the best faithfully reproduced baseline;
- lower false-negative retrieval for non-query-language decisive sources without overall critical-recall regression;
- no statistically supported absolute-quality regression in an adequately powered language;
- zero duplicate-root inflation in deterministic tests;
- a better recall/latency/token Pareto frontier than same-language and English-pivot retrieval.

Do not freeze numeric effect sizes before a powered development pilot. No SOTA or superiority result is claimed by the synthetic evaluator.

## Reproduction

\`\`\`bash
python -m py_compile scripts/research/polyglot_retrieval_matrix_v0.py
python -m unittest -v scripts/research/test_polyglot_retrieval_matrix_v0.py
python scripts/research/polyglot_retrieval_matrix_v0.py \\
  --cases scripts/research/fixtures/polyglot_retrieval_cases.synthetic.jsonl \\
  --results scripts/research/fixtures/polyglot_retrieval_results.synthetic.jsonl \\
  --split development --k 1 2 --bootstrap-reps 100
\`\`\`

The fixtures are deliberately synthetic. A score of 1.0 on the toy hybrid result is only a scorer sanity check, not a retriever performance result.
