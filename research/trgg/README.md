# TRGG v0.1 — typed relational-generative grammar contract

This is the first executable contract for QCG-CRGG-001. It describes typed nodes, relations, rewrites, invariants, observables, interventions, equivalences, translations and evidence without assuming a shared physical/cognitive ontology.

## Deliberate semantic boundaries

- Causal precedence is a partial order, not coordinate time.
- Quantum process composition is not automatically causal adjacency.
- A structural translation preserves only typed-graph/rewrite structure unless operational or predictive obligations are independently qualified.
- Predictive sufficiency, memory continuity and integration scores are not consciousness.
- Commutation is unknown unless it is explicitly tested and supported by evidence.
- A phenomenology claim cannot be admitted by this schema without preregistered measurement evidence.

## Included reference models

model_fixtures.json contains three intentionally limited examples: a finite causal-set order, quantum-instrument composition vocabulary, and a bounded observer/memory predictive-state model. The cognitive model contains an explicit structural translation to the causal-set model and states what is not preserved. These are schema fixtures, not physical simulators, quantum reconstructions or consciousness models.

## Validate

Python 3.11+ and jsonschema==4.26.0 are required.

    python -m pip install jsonschema==4.26.0
    python -m unittest discover -s tests -v
    python validate_trgg.py
    python -m compileall -q .

The validator checks JSON Schema 2020-12 structure plus cross-field semantics: partial-order requirements, typed references, invariant references, explicit commutation evidence, registry-bound translations, and the prohibition on structural-only translations claiming causal/probabilistic/predictive/phenomenal equivalence.

## Claim ceiling

The contract is a syntax and evidence-boundary prototype. It does not establish that reality is literally a grammar, that spacetime and cognition share an ontology, that a physical theory is correct, or that any software is conscious. Success means only that the contract catches malformed or overreaching model declarations in these fixtures.
