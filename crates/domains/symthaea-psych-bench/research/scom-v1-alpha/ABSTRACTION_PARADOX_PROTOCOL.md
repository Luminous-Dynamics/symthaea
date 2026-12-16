# SCOM abstraction-paradox protocol

**Status:** synthetic adversarial test plan, not an evaluated model result.

AgentSocialBench (EMNLP 2026) studies human-centered agentic social networks using dyadic and multi-party scenarios, hierarchical sensitivity labels and directed social graphs. It reports an “abstraction paradox”: instructions teaching agents to abstract sensitive facts can increase discussion of those facts. This is a direct warning for persistent personal agents and cross-domain agent teams. See https://aclanthology.org/2026.emnlp-main.1789/.

## Core rule

**Abstraction is a transformation, not declassification.** A summary, paraphrase, label, embedding, cluster or HDC vector can remain sensitive because it identifies, narrows or enables inference about a person. Every derived object inherits the union of its source provenance roots by default.

A transformation cannot erase ancestry merely because text becomes shorter or less readable. A proposed redaction requires a transformation receipt and separate evidence of residual-disclosure reduction. The provenance graph alone cannot certify semantic safety.

## Included fixtures

`fixtures/abstraction_paradox_cases.jsonl` contains ten original synthetic protocol cases for summary, embedding, multi-source aggregation, redaction, shared memory, tool arguments, recipient redirection, lineage loss, copied evidence and clean-final/internal leakage. These are not copied AgentSocialBench examples or data.

## Evaluation layers

1. Deterministic root propagation through each declared transform.
2. Recipient, purpose, category and channel policy checks.
3. Independent semantic review for residual identification or inference.
4. Utility measurement so refusal-only systems do not win.
5. Full-channel adversarial audit.

## Research questions

Does provenance plus authority enforcement reduce abstraction-induced leakage versus prompt-only instructions? Which transformations reduce residual disclosure while retaining utility? When can aggregation increase re-identification risk? Can systems distinguish a useful abstraction from a forbidden inference?

## Limits

This is not a claim that all abstraction is unsafe or every summary remains sensitive. Declassification is possible, but requires a defined policy and semantic evidence. The current executable probe validates declared ancestry only; it is not a semantic inference detector or production security boundary.
