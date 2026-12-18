# Broca strict LLM-frame normalizer v0.1

**Status:** deterministic normalizer with synthetic tests. It is not a natural-language parser, an independently validated semantic parser, or a truth/entailment oracle.

## Purpose

The Broca output adapter needs a proposition sidecar tied to the exact generated text. This tool converts a separate structured extraction response into that sidecar. It does not call an LLM, read a Broca checkpoint, or infer propositions from the structured decoder's NSM primes.

It is deliberately narrower than src/knowledge/llm_extraction.rs: exactly one FACT, exactly one RELATION, explicit entity and role declarations for every entity, explicit causal=yes|no, explicit negated=yes|no, and explicit numeric confidence fields are required. Unknown entity types, missing or extra roles, default-like booleans, multiple relations, semantic-role collisions, and unsupported lines are rejected.

## Semantic preservation rules

- Subject/object role values come only from explicit ROLE assignments.
- All declared entities must have unique explicit roles; all assigned roles must map to declared entities. Extra labelled participants are preserved in the argument map.
- causal=yes is accepted only with subject=Cause and object=Result roles.
- Negation is mapped only from an explicit yes/no field.
- Modality, epistemic status, and temporal relation remain unknown; the source response format does not provide them.
- Confidence is retained as an uncalibrated extraction score, never promoted to probability.
- Evidence reference is the SHA-256 of the exact generated text. This binds the sidecar to the text but does not prove entailment.
- Multi-relation and multi-fact records fail closed; v0.1 does not silently choose one proposition.

## Input JSONL

Each line contains case_id, source_text, and extraction_response. The source_text must be the exact generated text from the Broca report.

Example extraction_response:

    FACT:
      ENTITY: Alice | Person | 0.99
      ENTITY: Bob | Person | 0.98
      RELATION: Alice | helps | Bob | no | no | 0.72
      ROLE: Alice = Agent
      ROLE: Bob = Patient

## Run

    python3 research/broca-strict-normalizer/normalize_llm_response.py \
      --input /tmp/broca-extraction-input.jsonl \
      --out /tmp/broca-propositions.jsonl

Then pass the generated JSONL as --propositions to research/broca-output-adapter/adapt_broca_report.py.

Run tests:

    python3 -m unittest discover -s research/broca-strict-normalizer -p 'test_*.py' -v

## Qualification limits

- Synthetic fixtures only; no Broca checkpoint, live LLM, or public corpus was run.
- The structured extraction response remains an LLM-produced hypothesis and requires independent gold frames and adjudication.
- The normalizer has no calibrated confidence, source-span alignment, coreference, multi-event matching, modality/temporal parser, or entailment model.
- Parser name/version identifies this normalizer contract, not the upstream LLM or prompt. Record those separately in experiment metadata before benchmark use.
