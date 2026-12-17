# Polyglot: two-sided evidence gating and cross-language sufficiency v0.1

**Status:** research/architecture specification; no model run, native-speaker adjudication, external dataset ingestion, or performance result is claimed.

## Executive proposal

Build a *two-sided evidence gate* around the existing Symthaea/Mycelix stack:

1. **Before generation:** assess whether the retrieved evidence set is sufficient for the scoped question (RINSE-style pre-answer gate).
2. **During evidence acquisition:** when mandatory facets remain unresolved, let the existing claim-obligation-directed investigation programme choose only permitted, budgeted observations. Predictions are not evidence.
3. **After generation:** verify every atomic answer claim against exact, admissible evidence and preserve support, refutation, conflict, unknown, scope, and temporal status (existing REA typed-claim owners; compare SURE-RAG).
4. **At answer emission:** bind claim-level citations to exact source spans and preserve document/source identity (Evidence-Based Generation-style evaluation).

The novelty target is not a new retriever, model, evidence graph, planner, claim calculus, or receipt. It is the **measurable composition of pre-answer sufficiency, obligation-directed acquisition, post-answer warrant, and cross-language evidence availability** using the existing owners.

A passing pre-generation gate never proves an answer true. A failed post-generation claim check cannot be compensated by a pre-generation pass. The two gates are non-compensatory.

## Ownership and composition

- **#10544 AFR-FACT-001:** AfrIFact data admission and the African-language retrieval/extraction/fact-checking pipeline.
- **#10531 SA-FACT-001:** Multi-Hall-SA and South African cross-lingual hallucination evaluation.
- **PR #14473:** read-only pre-generation evidence-sufficiency evaluator and its paired-case protocol. Score semantics distinguish ordinal ranking scores from calibrated probabilities.
- **#11108 / PR #11110:** claim-obligation-directed acquisition benchmark; owns obligation readiness and acquisition-policy evaluation.
- **#11125 / PR #11127:** planner-runnable inputs and the mathematical/observed-evidence boundary; owns adapters into existing EIG/EVSI/minimax planners.
- **#10629:** typed claim entailment and evidence falsification semantics.
- **#10314:** existing benchmark-run receipt owner; do not add another receipt format.
- **Mycelix #5451 / #3022 / #10410:** evidence-plane, canonical source identity, provenance-family and common-mode semantics.

No component in this design may copy upstream Evidence identity, source-root identity, currentness, authority or run-receipt semantics.

## Paradigm shifts

### 1. From passage relevance to set-level, question-relative sufficiency

A passage can mention the right entities and still omit the date, quantity, population, relation, exception or causal step needed to answer the question. Conversely, multiple individually incomplete passages may jointly suffice. Sufficiency must be evaluated over the *joint set* relative to an atomic, scoped question.

Keep three diagnostics distinct:
- facet coverage: which required parts of the question are covered;
- passage answerability: whether any admitted passage actually contains an answer-bearing proposition;
- joint bundle sufficiency: whether the evidence set collectively supports an answer to the exact question.

The gold sufficiency label remains independently adjudicated. The scorer may validate annotation consistency, but it must not define the gold label as a mechanical function of the same features the candidate model is evaluated on.

### 2. From one gate to two non-compensatory gates

The pre-answer gate evaluates whether it is reasonable to spend generation compute. The post-answer verifier evaluates whether the generated answer's *specific claims* are supported, refuted, conflicted or unresolved by the evidence.

A bundle may be enough to generate a candidate while a particular generated claim is still unsupported. Conversely, a cautious answer may contain one well-supported claim and one unsupported claim. Verification must be claim-granular, not answer-level majority voting.

### 3. From retrieve-more loops to proof-obligation-directed acquisition

A missing facet becomes a diagnostic for the existing #11108/#11125 process, not a new planner command. The current planner chooses among already-authorized candidate observations using its own qualified inputs. A predicted observation cannot close an obligation. Only an actual, independently admitted observation can change the evidence state.

Do not conflate:
- expected information gain;
- robust information gain;
- expected value of sample information;
- minimax regret;
- proof-obligation closure;
- authority to execute an observation.

### 4. From language parity by final score to language-conditioned evidence availability

A model can have equal answer accuracy across languages while relying on parametric memory in one language and retrieved evidence in another. Conversely, a retrieval system can systematically suppress answer-critical documents written in languages other than the query language.

Measure whether the *same semantic support* is retrievable and judged sufficient under controlled query-language/evidence-language changes. Separate naturally authored evidence from translations and machine translations. Language fairness is not just response fluency or final macro-F1.

### 5. From citations as decoration to claim-level proof obligations

Every answer claim must resolve to exact source spans and immutable source identity. Chunk IDs, source family, document revision, language, scope and span locator must survive extraction and generation. A line-level citation is not proof of entailment; it is an address that enables the downstream verifier to check the warrant.

## Two-sided pipeline contract

| Stage | Input | Output | Owner / boundary |
|---|---|---|---|
| Parse and scope | question | atomic claims/facets, entities, time, units, geography, population | AFR-FACT / Symthaea |
| Retrieve | scoped query + corpus snapshot | candidate sources/spans with original language and lineage | #10544 / Mycelix |
| Pre-answer sufficiency | question + joint evidence bundle | allow generation / retrieve more / abstain / human review; ordinal score or calibrated probability with explicit semantics | PR #14473 |
| Acquisition planning | unresolved obligations + eligible candidate observations | ranked authorized proposals with costs/risks | #11108 / #11125; no execution authority |
| Observation | admitted proposal | source-owned actual observation and receipt | collector / Mycelix / REA |
| Generate | sufficient bundle | answer candidate with atomic claims and exact citations | fixed generator arm |
| Post-answer verification | atomic answer claims + exact evidence spans | supported / refuted / conflicted / underdetermined / inapplicable / unverified | #10629 |
| Answer policy | verified claim dispositions | strongest supported wording, partial answer, abstention, or human review | policy/human-owned |

The join uses existing task/case IDs and #10314 run identity. Do not invent a second evidence bundle identity or generic execution receipt.

## Cross-language counterfactual matrix

### Languages and data admission

For Multi-Hall-SA, the paper's documented language set is English, isiZulu, isiXhosa, Sepedi and Sesotho. Its four factual-error categories are temporal, entity, numerical and location errors. The published study reports that evaluated models detected up to 23.6% fewer hallucinations in South African languages than English, while its knowledge-augmentation setup reduced the average cross-lingual gap by 59.4%. These are the paper's results, not Symthaea results.

For AfrIFact, pin exact release revision and configuration before claiming language/domain coverage. Do not infer that every language has every domain. Dataset-wrapper licensing does not automatically clear original source-document rights.

### Factorial design

Construct semantic item families, then create controlled variants across:
- query language;
- evidence language(s);
- source origin: native-authored, professionally translated, machine-translated;
- answer-support state: sufficient, missing facet, contradictory, mixed, temporally stale, scope mismatch, source inadmissible;
- error type: entity, time, number, location, relation/multi-hop, attribution, population completeness;
- domain: culture/news, public administration, health/education where the dataset rights and annotations support it.

A paired *query-language swap* keeps the underlying question meaning, evidence bytes, source roots, scope and support state fixed while changing the query language. A paired *evidence-language swap* keeps query meaning and support state fixed while using human-validated semantically equivalent evidence in another language. Native-origin items are a separate stratum; do not force a translation equivalence assumption onto them.

Within each sufficient/insufficient contrast pair, keep query language, evidence-language set, semantic item, source roots and all non-target nuisance variables matched. Across pairs in the same semantic family, vary the language cell. Split by semantic family and source-root family, not random rows. A semantic equivalence label must be native-speaker adjudicated and must not be inferred from embedding similarity.

### Core cross-language measurements

- answer-critical source/span Recall@K, MRR and nDCG per query/evidence-language cell;
- source-family recall and source-language distribution;
- pre-answer pairwise discrimination and AUROC, plus false-allow and sufficient-block rates;
- per-language absolute quality and worst-language quality;
- paired within-family change in sufficiency score and gate decision under query-language/evidence-language swaps;
- matched-family language gap and its family-cluster bootstrap interval;
- span extraction/attribution and claim-evidence relation macro-F1;
- post-answer unsupported-claim rate, contradiction recall, citation precision/coverage and exact span locator validity;
- end-to-end answer-plus-evidence joint score;
- retrieval, gating, acquisition, generator and human-review cost separately.

Do not optimize only the English-vs-target gap: equal poor performance is not success. Do not report a macro-average without the worst-language and per-language results. The cross-language invariance metric applies only to native-speaker-adjudicated equivalent pairs.

## External comparison and non-comparable results

- **RINSE** (arXiv:2609.37469, September 2026): pre-answer sufficiency ranking using facet coverage, passage answerability and joint-context sufficiency; reports 0.837 pairwise accuracy across six English QA datasets. This is the nearest pre-generation comparator. Its ordinal score is not a calibrated probability.
- **SURE-RAG** (arXiv:2605.03534, revised July 2026): post-answer, answer-conditional set-level verification with supported/refuted/insufficient outcomes. It reports 0.9075 Macro-F1 on its HotpotQA-RAG setting and a lower risk at fixed coverage. These results are not directly comparable to RINSE's pre-answer task or Multi-Hall-SA.
- **Evidence-Based Generation (EBG)**, Findings EMNLP 2026: line-level citations and joint answer-plus-evidence evaluation; it identifies failures where at least one relevant chunk is retrieved but not all required chunks, and where chunking loses document-level identity context.
- **LAURA**, ACL 2026: identifies language bias in multilingual RAG reranking and aligns retrieval with downstream utility; use as a cross-lingual retrieval/reranking comparator where the released code, languages, models and data allow a faithful reproduction.
- **Multi-Hall-SA**, Findings EACL 2026: the direct South African-language hallucination benchmark, not a retrieval-sufficiency benchmark.
- **AfrIFact**, EMNLP 2026: broader African-language retrieval, extraction and fact-checking; config-level language/domain coverage must be pinned.

A leaderboard number from one track must never be used as a SOTA comparison for another track. Match task, language, evidence, generator, budget and scoring contract before comparing.

## Experimental arms

### Pre-answer gate
1. always allow;
2. always block / retrieve more;
3. facet coverage only;
4. passage answerability only;
5. joint bundle sufficiency;
6. reproduced RINSE where the released artifact permits;
7. language-/source-aware gate using existing provenance and scope inputs.

### Retrieval and acquisition
1. BM25;
2. multilingual dense retrieval (exact model/revision);
3. hybrid lexical+dense;
4. query translation / evidence translation baselines;
5. standard reranker;
6. LAURA / DELTA where reproducible;
7. existing #11108 policy arms: random eligible, cost-only, obligation-first, point EIG, robust EIG, EVSI/minimax and combined obligation gate.

Use identical corpus snapshots, evidence-token/context budgets, query sets and downstream limits. The acquisition planner sees only agent-visible contracts. Oracle outcomes and gold effects remain grader-side. Actual observations—not predicted effects—can close obligations.

### Post-answer verifier
1. generator with no evidence gate (control);
2. pre-answer gate only;
3. post-answer claim verifier only;
4. both gates;
5. oracle evidence / oracle spans / oracle extraction / oracle warrant as separate diagnostic interventions.

Keep the generator fixed across arms. Exact post-answer claim verification must be performed by the existing #10629 owner, not reimplemented in this benchmark adapter.

## Hard gates and scorecards

Never collapse the following into a single weighted score:

- false-allow / false-ready rate;
- useful sufficient-case coverage and sufficient-block rate;
- claim support precision/recall, contradiction recall and underdetermined correctness;
- exact citation/span validity and unsupported-claim rate;
- source-root independence and stale/scope-mismatch acceptance;
- worst-language quality and paired cross-language invariance;
- time/cost-to-sufficient-evidence and human review burden;
- p50/p95 latency, context tokens, tool calls, energy and API cost.

Deterministic negative controls require zero false-ready/false-support accepts. Population-rate claims require adequately powered, held-out source and question families, independent adjudication and cluster-aware confidence intervals. Always-abstain is not a pass because it has no useful coverage.

## Falsifiers

The proposed architecture fails its registered claim if:
- a missing mandatory facet is allowed to generation in a deterministic negative control;
- query/evidence language changes suppress answer-critical evidence without the system recognizing the gap;
- source mirrors or translated copies receive false independence credit;
- an answer claim is marked supported without an exact admissible evidence span;
- a post-answer verifier silently promotes conflicted, stale, scope-mismatched or unknown evidence;
- model predictions or expected acquisition outcomes close a proof obligation before an actual observation exists;
- qualification data influence score calibration, thresholds, prompt selection or policy choice;
- the pipeline reduces false answers only by collapsing useful answer coverage.

## Delivery sequence

1. Complete review of #14473's pre-answer scorer and its score-semantics correction.
2. Pin and audit the actual Multi-Hall-SA and AfrIFact data revisions/configurations/rights.
3. Create native-speaker-adjudicated semantic families and cross-language paired variants; keep source and family groups disjoint across splits.
4. Reproduce BM25, multilingual dense, hybrid, translation and RINSE baselines on identical evidence budgets.
5. Feed unresolved facets to #11108/#11125 as diagnostics; do not add a scheduler or promote predictions to Evidence.
6. Run the fixed generator and existing #10629 verifier; compare pre-gate only, post-verifier only and two-sided gating.
7. Report per-stage failures, per-language/worst-language quality, paired source-family intervals and resource cost.
8. Seek independent native-speaker, retrieval and claim-verification review before any superiority statement.

## Claim ceiling

This specification defines an evaluation programme and composition boundary. It does not establish that Symthaea is more accurate, that every language is covered, that a particular source is true, or that an evidence-sufficiency score proves factual correctness. Any performance statement remains limited to the pinned languages, domains, datasets, models, source families, budgets and verifier version actually measured.
