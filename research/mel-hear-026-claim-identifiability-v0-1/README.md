# MEL-HEAR-026 — claim-level musical identifiability v0.1

**Status:** finite-class reference evaluator authored and locally tested; no real-audio or continuous-model qualification claimed.

The benchmark asks whether a requested musical property is invariant across every admissible explanation in a declared finite model class. A source may be ambiguous while a property of the mixture is identified. This avoids both overclaiming a unique source assignment and unnecessarily abstaining on every related musical question.

## Run

```bash
python3 generate_fixtures.py --out /tmp/mel-hear-026
python3 -m unittest discover -s tests -v
python3 evaluate.py /tmp/mel-hear-026/case-set-v0.1.json \
  /tmp/mel-hear-026/reference-run-v0.1.json \
  --out /tmp/mel-hear-026/report.json
```

## Cases

- Same-pitch unison: the mixture's 440 Hz pitch presence is identified; which source generated it is not.
- Incomplete candidate set: a singleton among observed candidates is `unresolved_in_candidate_set`, never certified as identified.
- Residual threshold: out-of-tolerance explanations are excluded under a declared forward-residual rule.
- No compatible explanation: disposition is `not_estimable`.
- Harmonic ambiguity: perceived 220 Hz pitch can be invariant while the physical fundamental is not.
- Stereo diversity: added observation constraints reduce a source-position identified set in the controlled fixture.

## Certificate semantics

For query q and admissible hypothesis set H(x):

`IdentifiedSet(q | x, H) = { q(h) : h in H(x) }`

A singleton is identified only when the finite candidate universe is explicitly declared exhaustive *within its scope* and carries a completeness-attestation digest. Multiple values are a concrete non-identification witness when the class is exhaustive; in an incomplete set they establish only non-identification within the candidate set. Zero compatible hypotheses are not estimable, not a negative.

The evaluator recomputes admissible hypotheses, values, and witness pairs. It does not trust model-provided claims that a property is identified or that a witness is valid.

## Research limits

This is a finite-class evaluator. SHA-256 references and a declared completeness-attestation digest do not independently prove the physical completeness of a model class. Real audio requires explicit model assumptions, validated forward models, held-out interventions, and independent review. Continuous/local identifiability (for example Jacobian sensitivity) is not implemented in v0.1.
