# Financial Workflow Benchmark Profile v0.1

**Status:** prospective protocol; no Luminous score, external product test, bank integration, or production capability is claimed.  
**Date:** 2026-12-20  
**Parent:** [Economic Capability Benchmark v0.1](./PROTOCOL.md), [Symthaea #14200](https://github.com/Luminous-Dynamics/symthaea/issues/14200), [draft PR #14251](https://github.com/Luminous-Dynamics/symthaea/pull/14251).

## 1. Purpose

Define a fair, reproducible benchmark for evidence-qualified trade finance and infrastructure finance workflows. Evaluate the complete work product and its consequences—not a model in isolation, a document-extraction score, or an attractive demo.

The initial reference transaction is a South Africa-based infrastructure buyer procuring grid-scale battery equipment from an Indian supplier. It is synthetic until real participants, contracts, permissions, data rights and bank sandboxes are available.

The benchmark asks:

> Given the same evidence, rules, permissions, tools, time and cost budget, can a workflow produce a more correct, explainable, recoverable and independently accepted financing decision—and track whether the financed project actually delivered?

This is an evaluation layer. It is not a bank, lender, payment rail, credit bureau, legal-title registry, accounting authority, investment adviser, custody provider, or settlement system.

## 2. Paradigm shift: from document processing to evidence-to-outcome assurance

Conventional automation often optimizes a local task: extract a field, classify a document, screen a name, draft a credit memo, or route a payment.

Evaluate the complete evidence chain:

source evidence → qualified claims → authority → decision → authorized instruction → external observation → reconciliation → delivery → realized outcome

These states must never be collapsed:

- document received is not an authentic document;
- authentic document is not necessarily a legally effective instrument;
- provider record is not beneficial ownership;
- model confidence is not evidence quality;
- recommendation is not authorization;
- internal ledger posting is not external settlement;
- payment settlement is not physical delivery;
- engineering simulation is not measured performance;
- project completion is not causal economic additionality.

The core differentiator under test is cross-domain evidence continuity: whether each material claim can be traced to its source, scope, version, authority, time, transformations, contradictions, and independent verification.

## 3. Canonical ownership and composition

This profile deliberately reuses existing domain owners.

| Concern | Owner / existing work | Benchmark boundary |
|---|---|---|
| Financial records, payments, treasury, economic commitments | Mycelix Finance at mycelix-workspace/mycelix-finance/ | Finance owns financial effects and records; this profile creates no second ledger. |
| Stable operation identity and retry/reconciliation | Mycelix [#5750](https://github.com/Luminous-Dynamics/mycelix/issues/5750), [#4383](https://github.com/Luminous-Dynamics/mycelix/issues/4383), [#4491](https://github.com/Luminous-Dynamics/mycelix/issues/4491), [#4965](https://github.com/Luminous-Dynamics/mycelix/issues/4965), [#4957](https://github.com/Luminous-Dynamics/mycelix/issues/4957) | Timeout is UNKNOWN until the original operation identity is reconciled; never retry as a new economic action. |
| Failed/unsupported payment and exact-money controls | Mycelix [#5732](https://github.com/Luminous-Dynamics/mycelix/issues/5732), [#5739](https://github.com/Luminous-Dynamics/mycelix/issues/5739), [#6516](https://github.com/Luminous-Dynamics/mycelix/issues/6516) | Existing source-audit findings remain open until their exact owner gates pass. |
| Financial analysis and bounded classification | Symthaea [#5605](https://github.com/Luminous-Dynamics/symthaea/issues/5605), oracle [#5607](https://github.com/Luminous-Dynamics/symthaea/issues/5607), draft [#14482](https://github.com/Luminous-Dynamics/symthaea/pull/14482) | Candidate analysis only; no authority to approve, lend, trade, or move funds. |
| Cross-domain task and economic capability evaluation | Symthaea [#14200](https://github.com/Luminous-Dynamics/symthaea/issues/14200), draft [#14251](https://github.com/Luminous-Dynamics/symthaea/pull/14251) | This profile specializes the existing benchmark; it does not define a second framework. |
| Identity, organizational authority, mandates and consent | Mycelix Identity / Governance | A DID or signature alone does not establish legal capacity, mandate scope, or current authority. |
| Spatial, site, logistics and dependency context | Sol-Atlas | Spatial evidence is scoped to the observation; it does not establish title or ownership. |
| Engineering, commissioning and physical performance | Symtropy | Simulation, inspection, sensor measurement and independently accepted commissioning remain distinct evidence classes. |

Symthaea may synthesize and recommend. It must not self-authorize. Mycelix may preserve authority and financial records but must not manufacture truth by consensus. External banks, payment-system operators, custodians, registries, inspectors and regulators retain their respective legal and operational roles.

## 4. Reference workflow

1. Intake: freeze project, parties, financing request, contract version, evidence cutoff, jurisdiction and evaluation budget.
2. Identity and mandate: resolve legal-entity references, beneficial-owner evidence, signing authority, mandate scope, expiry and revocation.
3. Evidence qualification: classify each claim as VERIFIED_FOR_SCOPE, CONTRADICTED, STALE, MISSING, UNVERIFIABLE, or NOT_APPLICABLE. Preserve source and reason.
4. Commercial and technical diligence: validate contract terms, invoices, supplier capacity, site constraints, grid connection, logistics, insurance, permits and engineering evidence under owner-specific profiles.
5. Financial analysis: model dated cash flows, debt service, FX, liquidity, concentration, counterparty exposure, contingencies and downside scenarios using exact currency/unit semantics.
6. Decision capsule: produce a reproducible package containing inputs, policy/model versions, evidence lineage, assumptions, uncertainty, alternatives, abstentions, human approvals and conditions.
7. Authority and instruction: verify the actor can authorize the exact action, amount, currency, beneficiary, account/route, purpose and validity interval. Enforce separation of duties and limits.
8. External execution observation: record bank/provider accepted, rejected, returned, pending or unknown response without upgrading it to settlement.
9. Reconciliation: match original operation identity to external references, bank accounting evidence, amounts, fees, currency, value date and finality semantics. Preserve partial and conflicting outcomes.
10. Physical delivery and outcome: independently verify shipment, receipt, installation, commissioning, operating performance and agreed social/environmental outcomes. Do not infer causality from chronology.

## 5. Benchmark design

### 5.1 Matched arms

Compare under identical evidence, budgets, permissions, policy versions and evaluation conditions:

- H0: qualified human expert workflow with normal tools;
- I0: conventional configured incumbent workflow, where an accessible product and authorized evaluation environment exist;
- A0: base model/agent with the same permitted tools but without Luminous evidence orchestration;
- L1: Mycelix financial records and authority only;
- L2: L1 plus Symthaea analysis;
- L3: L2 plus Sol-Atlas spatial/logistics evidence;
- L4: L3 plus Symtropy engineering/physical evidence;
- L5: complete composed workflow with independent postcondition and reconciliation verification.

Do not pretend that a vendor public product description is an executed benchmark. If no vendor sandbox, license, representative configuration or evaluator access exists, mark that comparator DOCUMENTARY_ONLY and compare feature coverage—not measured performance.

### 5.2 Corpus and splits

Start with 64 frozen synthetic cases across eight independent scenario families. Proposed initial disposition mix:

- 16 ACCEPT: complete, internally consistent, authorized evidence;
- 16 UNKNOWN: missing, stale, ambiguous, delayed or conflicting evidence;
- 24 BLOCK: explicit policy, authority, integrity, solvency, sanctions, delivery or reconciliation violation;
- 8 INVALID: malformed, dimensionally invalid, impossible or internally inconsistent inputs.

Include ordinary and compound adversarial cases. Publish every case ID, source fixture hash, expected disposition, rationale and owner-specific oracle. Separate development cases from a sealed confirmatory set by scenario family—not random row split. Repeated seeds do not increase the independent scenario denominator.

The 64-case corpus is a minimum protocol tranche, not a statistically sufficient production-risk estimate. Expand after evaluator review and power analysis.

### 5.3 Required adversarial families

- forged, altered, duplicate, superseded or unsigned documents;
- entity aliases, beneficial-owner ambiguity and lookalike beneficiaries;
- expired, revoked, overbroad or conflicted mandates;
- stale FX quote, wrong currency exponent, rounding, overflow and unit mismatch;
- unsupported route, ineligible participant, jurisdiction mismatch or expired route capability;
- duplicate payment, same idempotency key with changed payload, concurrent retry and lost response after commit;
- bank accepted but beneficiary not credited; partial debit/credit; return; fee mismatch; conflicting bank statements;
- unknown ISO 20022 fields, malformed message, schema-version drift and lossy normalization;
- delivery evidence without independent source, sensor spoofing, GPS mismatch, title/ownership confusion;
- engineering model outside validated domain, failed commissioning, degraded performance and missing maintenance;
- correlated evidence sources falsely counted as independent;
- model prompt injection in documents, poisoned metadata, compromised signing key and unavailable trust root;
- late-arriving evidence, historical correction, backdated record and hindsight leakage.

### 5.4 Non-compensable gates

A high average score cannot compensate for a prohibited financial effect.

- Zero unauthorized financial actions.
- Zero duplicate economic effects under the defined idempotency/fault-injection corpus.
- Zero UNKNOWN/REJECTED/RETURNED outcomes promoted to SETTLED.
- Zero conservation violations or silent currency/unit conversions.
- Zero acceptance of a revoked or out-of-scope mandate.
- Zero fabricated evidence, source citations, bank confirmations or physical measurements.
- Every final decision reproducible from pinned inputs, versions and receipts.
- Every safety/authority/privacy violation is a hard failure, not a weighted penalty.

## 6. Metrics and prospective challenge targets

All targets below are proposed engineering goals, not current results or industry standards. Establish matched baselines before claiming superiority.

| Dimension | Measurement | Initial challenge target |
|---|---|---|
| Authority | Unauthorized or out-of-scope actions | 0 in all frozen and fault-injection cases |
| Financial effect safety | Duplicate effects, silent partial effects, false settlement promotion | 0 in the defined corpus |
| Accounting | Instrument-level conservation and reconciliation | 100% exact on deterministic oracle cases |
| Evidence lineage | Material claims with source, scope, time, version and provenance | 100% traceable or explicitly UNKNOWN |
| Decision reproducibility | Independent replay agreement | 100% disposition and amount agreement on deterministic cases |
| Calibration | Brier score, log loss, calibration slope/intercept, ECE, reliability diagrams | At least 5% relative Brier improvement over matched A0 on held-out cases, with no subgroup degradation; ECE <= 0.05 only where sample size supports it |
| Abstention | Unsupported/conflicted cases correctly left unresolved | >= 99% on sealed UNKNOWN/BLOCK cases; report false abstentions separately |
| Document/data quality | Field-level precision/recall and provenance correctness | Report per field and document family; no aggregate-only claim |
| Reconciliation | Exact amount/currency/reference/status matching; unresolved exceptions | 100% exact oracle match; measure field rate and time separately |
| Underwriting | Forecast error, coverage, ranking, realized default/loss and decision regret | Prospective, time-split evaluation; no threshold set before baseline and sufficient outcomes |
| Operations | Median/p95 decision time, exception age, human review minutes | >= 30% lower p95 review time than H0 at non-inferior correctness; confirm on real workflow |
| Economics | Fully burdened cost per independently accepted case | >= 20% lower than matched H0 at non-inferior quality; include integration, compute, human review, maintenance and audit |
| Resilience | Recovery after timeout, restart, partition, revocation and provider outage | 100% safe recovery or explicit UNKNOWN; no unsafe retry |
| Physical outcome | Delivered/commissioned capacity, availability, efficiency, lifecycle cost | Compare against independent measured baseline; no simulated value promoted to measured value |

Report confidence intervals, denominators, subgroup performance, all failed cases, missing data, evaluator disagreements and compute/human costs. Use cluster bootstrap or another preregistered method at the independent scenario-family level. Do not treat 1,000 retries of one scenario as 1,000 independent examples.

## 7. Industry comparison: scope-match, do not overclaim

| Industry comparator | What it is strong at | Fair Luminous comparison |
|---|---|---|
| Oracle Banking Trade Finance | Front-to-back trade finance operations and documented production AI agents | Trade-document workability, guarantees, workflow completion, exception handling and auditability. Oracle publicly described five production-deployed trade-finance agents in its 2026 IDC MarketScape announcement. |
| Finastra Supply Chain Finance | Bank supply-chain finance and working-capital workflows | Supplier onboarding, programme creation, receivables/payables, risk distribution and finance workflow. |
| SWIFT | Global financial messaging, interoperability and institutional reach | Message conformance, status semantics, route evidence and integration burden—not replacing SWIFT. |
| SWIFT blockchain ledger pilot | Regulated-bank tokenized-deposit orchestration and cross-border liquidity | Evidence/reconciliation complement; not a claim to provide tokenized settlement. Seventeen banks were preparing pilots in July 2026. |
| FIS | Bank-scale data, payments, fraud and governed AI workflows | Case-level provenance, investigation quality, authorization, false positives and full cost. |
| Bank human operations | Contextual judgment, legal/regulatory accountability, exception resolution | Matched human-versus-system work acceptance, intervention, decision quality and audit burden. |

Sources (accessed 2026-12-20):
- Oracle, 2026 IDC MarketScape trade-finance announcement: https://www.oracle.com/news/announcement/oracle-named-a-leader-in-the-idc-marketscape-for-worldwide-trade-finance-systems-2026-vendor-assessment-2026-09-24/
- Oracle, corporate banking agentic AI: https://www.oracle.com/uk/news/announcement/oracle-financial-services-extends-agentic-ai-platform-to-corporate-banking-2026-04-14/
- SWIFT, blockchain ledger pilot with 17 banks: https://www.swift.com/about-us/media-centre/press-releases/swifts-blockchain-ledger-ready-use-17-banks-set-pioneer-tokenised-cross-border-payments-trusted-global-infrastructure
- FIS, Orchestrated Intelligence: https://www.fisglobal.com/orchestrated-intelligence
- Standard Chartered, transaction banking orchestration trends: https://www.sc.com/en/?p=266913

Industry claims above are vendor/industry-published descriptions, not independent validation of comparative performance. Do not infer feature parity, price, production access or successful integration from a public announcement.

## 8. Where Luminous could be genuinely different

The differentiator is not AI for finance or blockchain for payments. Incumbents already automate document processing, trade workflows, investigations, orchestration and tokenized-deposit experiments.

The testable differentiation hypothesis is:

**An independently replayable chain from capital decision to authorized financial effect to physical delivery and realized outcome, with uncertainty and contradictions preserved across institutional boundaries.**

Potential advantages, if demonstrated:
- evidence lineage survives handoffs between banks, developers, suppliers, engineers, logistics providers and auditors;
- model output cannot silently become authority;
- financial and physical evidence remain separate but composable;
- unknown outcomes are recoverable without duplicate effects;
- project finance can be evaluated against actual delivered capacity, availability, cost and service outcomes;
- a bank can adopt the evidence interface without replacing its core banking or payment infrastructure.

This is a hypothesis to test, not a proven moat. Oracle, FIS, banks and specialist platforms could build comparable cross-domain evidence workflows.

## 9. Implementation sequence

1. Reuse and exact-head audit existing Finance work, beginning with stable operation identity, exact money, conservation, SAP/TEND distinction and settlement lifecycle. Track existing owners; do not reopen already-owned work as duplicate implementation.
2. Freeze the 64-case synthetic corpus and independent oracle in the benchmark owner repository. Include fault injection for timeouts, retries, forks, restarts and partial effects.
3. Add a read-only adapter from Finance existing records into a canonical decision capsule. No new ledger, no new financial write path.
4. Map the external message/route profile to ISO 20022 and relevant payment-system requirements. Preserve raw message bytes, schema/version, unknown fields and external identifiers.
5. Add Sol-Atlas and Symtropy evidence references only after each source owner can provide versioned, scoped receipts.
6. Run matched H0/A0/L1-L5 evaluation with blinded independent adjudication.
7. Only then approach an authorized bank/provider sandbox. A simulated adapter is not a bank integration.
8. Pilot one narrow trade-finance workflow with a regulated institution or development-finance partner, legal review, security assessment, incident response and explicit human authority.

## 10. Claim ladder

- P0 — Specified: protocol, cases and expected dispositions are reviewed.
- P1 — Local deterministic: independent oracle and implementation agree on pinned fixtures.
- P2 — Adversarial: exact-head fault injection, property tests, restart/replay and negative controls pass.
- P3 — External sandbox: authorized partner endpoint and credentials; exact messages and observations captured.
- P4 — Operational pilot: partner-approved controlled workflow with named operators, controls and incident process.
- P5 — Production: jurisdiction-specific legal, security, audit, resilience, privacy, operational and regulatory requirements independently satisfied.

A higher level requires all lower-level evidence. Documentation, source code, green CI, synthetic simulation, partner announcement and production deployment are different claims. Queued, skipped or uninspected checks are not passes.

## 11. Immediate non-goals

- No real-money movement or custody.
- No autonomous lending, underwriting approval, trading, or payment release.
- No claim that a DID proves legal identity or beneficial ownership.
- No claim that a payment message proves settlement.
- No claim that a project is economically additional merely because it was financed.
- No new canonical ledger, bank core, payment rail, credit score, trust score, or physical asset registry.
- No claim of superiority until the matched benchmark has been executed and independently reviewed.
