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

model_fixtures.json contains six intentionally limited examples: a finite causal-set order, quantum-instrument composition vocabulary, bounded observer/memory predictive state, shared-grammar reference, Chain Theory's finite qutrit-qubit record/readout construction, and an exact Bell-state CHSH witness. The cognitive model contains an explicit structural translation to the causal-set model and states what is not preserved. Chain Theory's fixture explicitly keeps the photon/alpha mapping conjectural. The Bell fixture records only a finite operator-algebra witness, not a full GPT reconstruction. These are typed contract examples, not physical simulators or consciousness models.

## Validate

Python 3.11+ and jsonschema==4.26.0 are required.

    python -m pip install jsonschema==4.26.0
    python -m unittest discover -s tests -v
    python validate_trgg.py
    python -m compileall -q .

The validator checks JSON Schema 2020-12 structure plus cross-field semantics: partial-order requirements, typed references, invariant references, explicit commutation evidence, registry-bound translations, and the prohibition on structural-only translations claiming causal/probabilistic/predictive/phenomenal equivalence.

## Claim ceiling

The contract is a syntax and evidence-boundary prototype. It does not establish that reality is literally a grammar, that spacetime and cognition share an ontology, that a physical theory is correct, or that any software is conscious. Success means only that the contract catches malformed or overreaching model declarations in these fixtures.


## Newly admitted reference models (v0.1 contract expansion)

- `shared-grammar-reference-v0.1` — grammar derivation, world instantiation, observation-only inference and explicit abstention on non-identifiability. Evidence remains `local_only`.
- `chain-theory-qutrit-qubit-finite-reference-v0.1` — qutrit/qubit factor composition and finite record/readout operations. The exact finite computation is classified as a finite check; the photon and alpha physical identifications are explicitly listed as non-claims.
- `quantum-bell-state-exact-witness-v0.1` — exact Bell-state probabilities in Q(sqrt(2)), CHSH=2sqrt(2), normalization, no-signalling and the declared operator assumptions behind Tsirelson's bound. It does not claim a full GPT reconstruction.

The schema now admits a `formal_system` domain and typed `grammar_derivation` / `world_instantiation` relation semantics. This does not make formal grammars physical ontologies: the contract still records translations by scope and requires structural-only mappings to state what they do not preserve.
