# MEL-HEAR-026 — claim-level musical identifiability v0.1

**Date:** 17 December 2026  
**Status:** finite-class Python reference evaluator authored and locally tested; no real-audio or continuous-model qualification is claimed.  
**Issue:** [#14556](https://github.com/Luminous-Dynamics/symthaea/issues/14556)

## Core thesis

A unique source decomposition is not necessary to identify every musical property of a mixture. Two same-pitch sources can be observationally interchangeable while the presence of that pitch in the mixture is certain. Conversely, a model that selects one source explanation overclaims; a model that abstains from every related question discards valid information.

For observed recording (x), declared model class (H), and query (q), compute the identified set:

`IdentifiedSet(q \mid x,H)=\{q(h):h\in H(x)\}`

where (H(x)) includes only hypotheses that pass the preregistered observation-compatibility rule. A query is identified only when the set is a singleton **and** the finite hypothesis class is declared exhaustive within its explicit scope with a completeness-attestation reference.

This is not a posterior probability. Model confidence, query uncertainty, and identifiability disposition must remain separate.

## Relation to current research

Ogawa and Matsumoto (17 March 2026), *Identifiability in Blind Source Separation through Stabilizer Shrinkage: Unifying Non-Gaussianity and Observation Diversity* (arXiv:2603.16352), study how source-statistical constraints and observation diversity can reduce residual ambiguity. Their Jacobian-sensitivity analysis motivates a later continuous/local identifiability diagnostic. V0.1 deliberately starts with exact finite hypothesis sets rather than claiming that finite enumeration solves global identifiability.

SAM Audio (ICML 2026) supports text, visual, and temporal-span prompting, but Meta's overview notes that highly similar events (for example a singer within a choir or an instrument within an orchestra) remain difficult to separate. DeFormer (16 December 2026) extends music separation to twelve targets and reports 6.59 dB mean cSDR on its held-out set. The 2026 TISMIR evaluation-platform paper highlights that source-separation quality itself has multiple dimensions; Bleedless and Fullness distinguish leakage from missing target content. None of these signal-level scores tells us by itself whether a particular downstream musical property is identifiable.

References:
- https://arxiv.org/abs/2603.16352
- https://proceedings.mlr.press/v306/shi26u.html
- https://ai.meta.com/blog/sam-audio/
- https://arxiv.org/abs/2612.27220
- https://reference-global.com/article/10.5334/tismir.366

## Architecture boundaries

- #14335 creates and evaluates temporal source/event graph hypotheses, including graph-level ambiguity.
- #14227 owns source bytes, sample clocks, and multi-view observations.
- #14365 owns qualified reference envelopes and annotator disagreement.
- #14514/#14535 own dependence-aware posterior updates and action-bound receipt references.
- #14537 measures how separator outputs affect downstream musical-property claims.
- MEL-HEAR-026 projects an admitted hypothesis set onto a requested property and verifies the resulting claim certificate.

This work must not create another source/event graph representation, audio separator, generic posterior engine, or graph matching algorithm.

## V0.1 contract

Each case binds:
- observation audio and sample-clock digests;
- model-class identity, scope, and explicit exhaustive/incomplete declaration;
- a completeness-attestation digest when exhaustive;
- a preregistered forward-residual metric and threshold;
- typed property queries;
- bounded hypotheses, each with predicted observation digest, parameterization digest, normalized residual, and property values.

The evaluator recomputes compatible candidates, sorted identified values, disposition, and deterministic witness pair. It does not trust a caller's reported identified set or witness.

Dispositions:
- `identified_within_declared_class`: singleton in an explicitly exhaustive finite class.
- `non_identified_within_declared_class`: multiple admissible values in an exhaustive class.
- `non_identified_within_candidate_set`: multiple values in a non-exhaustive candidate set.
- `unresolved_in_candidate_set`: singleton among incomplete candidates; no uniqueness certification.
- `not_estimable`: no hypothesis passes compatibility.

## Frozen synthetic fixtures

| Case | Identifiability result |
|---|---|
| Same-pitch unison | Mixture pitch presence identified; source-A attribution non-identified; source count identified |
| Incomplete candidate set | Singleton remains unresolved |
| Residual threshold | Out-of-tolerance hypotheses excluded |
| No compatible hypothesis | Not estimable |
| Harmonic ambiguity | Perceived 220 Hz pitch identified; physical 110/220 Hz fundamental non-identified |
| Stereo diversity | Added observation constraint shrinks source-position identified set in the controlled case |

The stereo and harmonic examples are controlled logical fixtures; they do not validate a real acoustic forward model.

## Metrics and prospective targets

Report identified-set exact accuracy, disposition accuracy, false-singleton rate, false-abstention rate, witness validity, model-class sensitivity, hypothesis-order/node-renaming invariance, and evaluation cost.

Prospective gates (not achieved capabilities):
- 100% exact identified-set recovery on finite synthetic known-answer cases.
- Zero positive identification for incomplete candidate classes.
- Zero invalid witness acceptance.
- Zero false-singleton claims on exact observational-equivalence controls.
- 100% invariance to hypothesis order and arbitrary hypothesis/node names.
- False-abstention published separately; abstaining on everything is not success.

## Local validation on 17 December 2026

- 20/20 Python tests passed.
- All four Draft 2020-12 JSON Schemas passed schema checks.
- Frozen case set, reference run, demo report, and 11 individual certificates validated.
- Reference enumerator reproduced 11/11 certificates; exact identified-set accuracy 1.0; zero false-singleton, false-abstention, and invalid certificates.

These validate the finite reference evaluator against its authored synthetic fixtures. They do not qualify a learned perception system, real acoustic forward model, continuous/global identifiability method, or general music understanding.

## Next research stage

1. Adapt #14335 graph outputs to query-specific values without collapsing alternative graphs.
2. Generate phase-aligned unisons, harmonic collisions, missing fundamentals, spatial diversity, and nuisance interventions from a validated forward renderer.
3. Test candidate-class completeness by adversarially adding omitted hypotheses; do not treat a completeness hash as proof by itself.
4. Add bounded local Jacobian/sensitivity diagnostics and distinguish singular-value conditioning from global uniqueness.
5. Couple active observation planning to property-level identified-set reduction: choose the next channel, window, or measurement that shrinks the requested query's identified set at the lowest cost.
6. Only then evaluate rights-cleared multitrack/real-performance cohorts and human reference envelopes.

The strongest eventual guarantee is not “we always recover the hidden sources.” It is a scoped, reproducible statement of which musical questions are answerable from which observations, which remain ambiguous, and what additional measurement could resolve them.
