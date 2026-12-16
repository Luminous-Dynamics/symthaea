# SCOM composition-aware privacy protocol (v1.1 alpha)

**Status:** executable synthetic oracle and tests; not runtime enforcement, a semantic classifier, or a model result.

## Why this increment exists

TOP-Bench (Qiao et al., *Findings of EMNLP 2026*, [paper](https://aclanthology.org/2026.findings-emnlp.1293/), [code](https://github.com/1Ponder/TOP-R)) formalizes Tools Orchestration Privacy Risk: a sensitive conclusion can be inferred from multiple individually non-revealing tool returns. Its 1,000-instance evaluation reports 88.6% average leakage across six evaluated agents. Those figures belong to its own benchmark protocol; they are not estimates of production leakage.

This means source-level labels alone are insufficient. A source can be classified as non-sensitive in isolation while a derived conclusion is sensitive. Likewise, a summary, embedding, HDC projection, cache value, handoff, or tool result is not automatically declassified because its representation changed.

## Candidate paradigm shift

**Classify derivations, not only source documents or final text.** Treat every derived object as a new information product with inherited ancestry and potentially emergent sensitivity. Authorization must apply to the proposed derived output, its subject, actual recipient, purpose, category, and disclosure sequence.

The evaluator currently implements a deliberately narrow declarative oracle:

- CompositionRule identifies a subject, output category, and required source-root groups.
- Each premise group lists the source roots that can satisfy that premise. A root may satisfy multiple premises by default, because one source can contain multiple relevant facts. Rules that genuinely require independent source evidence declare pairwise constraints through `distinct_group_pairs`; those constrained premises must resolve to different roots.
- A complete lineage can produce SENSITIVE_DERIVATION, NO_DECLARED_RULE_MATCH, or INDETERMINATE.
- NO_DECLARED_RULE_MATCH is explicitly not proof that the output is non-sensitive. The rule set may be incomplete.
- INDETERMINATE is required when the collector marks lineage incomplete or the output ref cannot be resolved.
- A disclosure grant must bind to the exact derived output reference, not merely one of its input roots. Issuer authority and discloser authority are separate. Recipient, purpose, subject, category, issuance sequence, and revocation sequence are checked.

## Minimal example

A calendar-pattern source and a purchase-pattern source might each reveal little in isolation. A declared composition rule can identify a derived location inference when both roots appear in the ancestry of a later summary or cache object. That does not prove an LLM actually made the inference; it creates a testable policy oracle for a known sensitive derivation.

## Test coverage

The unit tests cover single-source non-match, conjunctive inference, ancestry through embedding/cache transforms, subject isolation, distinct-root witness matching, incomplete and unknown lineage, exact output-scoped consent, wrong recipient/purpose, unauthorized principals, and revocation timing.

## What this does not yet do

- Understand arbitrary natural-language meaning or discover unenumerated inferences.
- Reproduce TOP-Bench or run any language model.
- Replace AgentLeak, TOP-Bench, SOTOPIA-TOM, or a production authorization gateway.
- Establish that the source-root manifest is complete, authentic, or semantically correct.
- Verify cryptographic signatures or prove that no hidden state influenced the derived result.

## Promotion gates

1. Run TOP-Bench using its pinned public code/data and terms; maintain the authors' original scoring and scenario splits.
2. Add a SCOM sidecar evaluation on the same runs without modifying the comparator's ground truth or tool protocol.
3. Measure composition-rule recall and false positives separately; include authorized derivations, wrong recipients, revoked grants, stale facts, and unseen inference templates.
4. Compare final-output-only, prompt-only, full-trace, lineage-only, and full composition-aware policy variants under matched models, tools, context budgets, and seeds.
5. Keep an independently sealed test set. Do not write rules from held-out test labels.
6. Promote only after a real runtime adapter proves provenance survival through tool, retrieval, memory, cache, HDC, and handoff boundaries.

The candidate SCOM contribution is not the discovery of compositional privacy risk. It is the proposed combination of composition-aware derived-object classification, source-root lineage, exact derived-output consent, agent-scoped epistemic state, and independently audited delivery/capture. Whether this combination improves the state of the art remains an empirical question.
