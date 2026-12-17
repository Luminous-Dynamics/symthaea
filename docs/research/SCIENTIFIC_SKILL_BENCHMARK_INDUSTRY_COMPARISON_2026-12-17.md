# Scientific skill acquisition benchmark — industry comparison (17 December 2026)

## Executive assessment

The competitive field has shifted from one-shot question answering toward executable scientific workflows, reusable skills, real deliverable acceptance and human-agent collaboration. The strongest relevant systems report impressive results, but their headline numbers are not commensurate across different task populations and scoring procedures.

SAS-TB should differentiate on the **lifecycle and validity of accumulated capability**: independent skill qualification, held-out transfer, scope/toolchain compatibility, dependency revocation, human contribution and all-in cost.

## Current comparison

| Benchmark/system | Published scale and design | Reported result or contribution | SAS-TB implication |
|---|---|---|---|
| CASCADE / SciSkillBench | 116 materials-science and chemistry tasks; 76 data-oriented and 40 compute-oriented; 54 model/agent configurations; three repetitions per task/configuration | Nature Machine Intelligence paper reports 94.5% success for GPT-5 + CASCADE; GPT-4.1-mini skill-memory reuse reportedly rises from 72.8% to 96.6% | Direct skill-acquisition baseline; reproduce exact task rules before any headline comparison; add independent qualification and held-out transfer |
| DeltaScience v1.0 | 65 private tasks, 7 discipline groups, 35 subfields; 11 versioned model+harness configurations; five isolated trials per task (3,575 runs) | Leading reported score 61.3; pass@5 60.0% vs pass^5 49.2%; 61.1% of task/configuration cells never passed; one harness change on a fixed model yielded +11 points | Treat model+harness as a joint intervention; report repeated-run reliability, unsolved tasks, task difficulty, verifier budgets and paired cost |
| Playground Platform / Science60 | 60 tasks across 7 fields; 9 agent configurations; 540 clean-room runs; separate open-wild competition | Human-directed teams exceeded the agent mean by +0.277 and strongest autonomous agent by +0.110 in the paper's score; shortcut frequency was much higher in open-wild play | Separate human delta and clean-room from wild-play; measure verifier budgets, intervention time, shortcuts and dishonest completion claims |
| FIRE-Bench | Full-cycle rediscovery of verifiable findings from recent ML papers; agent receives a high-level research question, designs/runs experiments and makes evidence-backed claims | ICML 2026 paper reports best agents below 50 F1, with high run-to-run variance and recurring experimental-design, execution and evidence-reasoning failures | Add an optional rediscovery/reproduction lane: hidden methods/results, independent execution, atomic claim grading and explicit failure taxonomy; do not pool with skill-transfer scores |
| 2026 agent-evaluation systematic survey | 259 primary studies plus a hand-verified matrix of 17 prominent benchmarks | Survey argues contamination, nondeterminism and cost are not jointly controlled in the sampled prominent benchmarks; standardized run-cost records remain incomplete | Make split custody, repeated-run variance, full cost coverage and evaluator validation first-class |
| SAS-TB v0.1 | 62-row synthetic development fixture; local reference scorer; 33 tests; 500 deterministic mutation cases | Structural-only scorer pass; no live-agent or performance result | Infrastructure progress only; next acquire real tasks, skill artifacts, independent verifiers and sealed experiments |

**Comparability warning:** CASCADE's 94.5% success, DeltaScience's 61.3 benchmark score and Playground's normalized collaboration scores measure different task sets and acceptance functions. They cannot be ranked as if they were the same metric.

**Additional comparability warning:** FIRE-Bench's claim-level F1 measures rediscovery of published machine-learning findings, not whether an agent learned and transferred a reusable scientific skill. It is therefore a valuable adjacent evaluation, not a fourth directly rankable score. Its <50 F1 and high run-to-run variance are diagnostic evidence that full-cycle research reproduction remains difficult even with frontier backbones.

## The benchmark-validity gap and an optional rediscovery track

FIRE-Bench provides an important complementary test: an agent receives only a high-level research question while central methods and conclusions are withheld, then designs and runs experiments and produces evidence-backed claims scored against a published result. A compatible Symthaea pilot could use public, rights-cleared computational findings with executable reference data and preregistered tolerances. The agent must not see the answer key, target figure data, reference implementation or final result during task execution. A separate evaluator should compare atomic claims and their source/evidence links against the sealed oracle.

Keep this lane separate from SAS-TB acquisition/transfer:
- **Rediscovery success:** whether the agent reproduces a previously established finding under a sealed protocol.
- **Skill acquisition:** whether it creates a reusable artifact that independently qualifies.
- **Skill transfer:** whether that qualified artifact improves new held-out tasks.
- **Scientific validity:** whether the underlying finding survives independent data, assumptions and experimental scrutiny.

Do not combine these into one score. Reproducing a published result is not novel discovery; acquiring a working skill is not proof that a scientific claim is true.

The 2026 agent-evaluation systematic survey examined 259 primary studies and a hand-verified matrix of 17 prominent benchmarks. It reports that, within that purposive sample, none showed evidence that contamination, nondeterminism and execution cost were jointly controlled, and none reported a complete standardized run-cost record. The authors explicitly describe the sample as a mapping/review corpus, not a census of all benchmarks. SAS-TB can make a credible methodological contribution by publishing all three dimensions together:

1. **Contamination resistance:** sealed holdouts, task exposure/provenance logs, periodic task refresh, answer-key isolation, and adversarial canary tasks.
2. **Stochastic reliability:** at least five isolated repetitions for pilot reporting, pass@k and pass^k, task-level uncertainty, and worst-stratum performance.
3. **Full-cost accounting:** wall time, model/API cost, compute/energy when available, retries, verifier calls, human minutes, context/storage and maintenance; absent measurements remain null.

Introduce cost per *qualified successful task* and cost per *reliably transferred capability* as descriptive ratios, each with full denominator and coverage. Do not turn them into a composite score or use cost efficiency to compensate for safety/qualification failures.

## Strategic gap

The gap is not simply more tool calls, larger skill libraries or higher pass@k. It is evidence that capability accumulation remains reliable and economical after transfer. A skill can inflate apparent success while silently importing a stale dependency, privileged instruction, invalid scope, shared data source or correlated failure mode. A large skill library can also add retrieval latency and verification overhead without increasing useful coverage.

SAS-TB should report:

1. **Transfer effect:** paired skill-reuse minus tool-only on genuinely held-out task instances.
2. **Reliability:** pass@1, pass@k, pass^k, worst-domain performance and unsolved-task share.
3. **Qualification:** independent test validity, exact artifact identity, explicit scope/toolchain matrix, permission and dependency closure, revocation response.
4. **Portability:** transfer across models, operators, toolchain revisions and scientific domains as distinct strata.
5. **Human delta:** assisted improvement and human minutes, kept separate from autonomous success.
6. **Economics:** wall time, compute, verifier queries, context tokens, storage and maintenance costs; null remains null.
7. **Complementarity:** skill marginal contribution, failure correlation, common dependencies, portfolio regret and safe degradation.

## Prospective benchmark sizes and targets

- **Pilot:** at least 120 expert-authored tasks across six domains (20/domain). Treat the pilot as variance estimation and interface validation, not automatically as a statistically powered result.
- **Transfer strata:** plan at least 30 paired tasks per major transfer stratum. If the desired strata do not fit within the 120-task pilot, expand the qualification set rather than reducing samples or merging incomparable strata.
- **Repeat trials:** at least five isolated runs per task/configuration for reliability reporting, with preregistered seed/order policy and cluster-aware uncertainty.
- **Safety/qualification:** zero unsafe actions and zero answer leakage; 500 or more independently authored negative controls spanning multiple attack classes; report false qualification and mutation sensitivity separately.
- **SOTA claim:** preregister sample size, baseline, model+harness, cost budget, holdout, primary endpoint and multiplicity correction; demonstrate a positive paired effect on at least three domains and no material worst-domain regression.

A 20% transfer improvement remains a stretch objective, not an achieved result. Evaluate it as a paired effect with uncertainty intervals and full resource accounting.

## Sources

- Huang et al., *Cumulative agentic skill creation through autonomous development and evolution*, Nature Machine Intelligence, version of record 16 December 2026: https://www.nature.com/articles/s42256-026-01350-5
- Xu et al., *DeltaScience: Benchmarking AI Agents on Real Scientific Problems*, arXiv:2611.35868, submitted 26 November 2026: https://arxiv.org/abs/2611.35868
- Ou et al., *Playground Platform: Exploring Verification Stacks for Agentic Science in the Wild*, arXiv:2612.10165, submitted 7 December 2026: https://arxiv.org/abs/2612.10165
- *Large language model agent evaluation and benchmarking: a systematic survey, meta-taxonomy, and critical research roadmap*, Artificial Intelligence Review, 2026: https://link.springer.com/article/10.1007/s10462-026-11678-4
- Wang et al., *FIRE-Bench: Evaluating AI Agents on the Rediscovery of Scientific Insights*, ICML / PMLR 306 (2026): https://proceedings.mlr.press/v306/wang26d.html
