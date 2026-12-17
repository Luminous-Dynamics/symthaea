# Chain Theory Supplement S9 — finite convention sensitivity audit v0.1

**Evidence class:** exact-decimal arithmetic over author-tabulated expressions  
**Scope:** all 16 evaluated numerical alternatives plus both not-evaluated rows printed in Supplement S9  
**Claim ceiling:** sensitivity arithmetic only; not a physical theory comparison and not an allegation of misconduct.

## Source and method

Pinned author source: [Chain Theory commit a28db8998bce5bd5ef11195c05f13c86cd9dac5c](https://github.com/physical-superintelligence/chain-theory/tree/a28db8998bce5bd5ef11195c05f13c86cd9dac5c), Supplement S9 in papers/alpha/supplement.tex.

Each S9 formula is represented as an exact four-coefficient radical tuple:
a + b√2 + c√3 + d√6, with its printed denominator. The inverse is evaluated using Python Decimal at 90-digit precision. Every published S9 row is retained; the two author-marked “not evaluated” alternatives remain null and are not imputed.

For each evaluated alternative, the report computes:
1. its inverse-alpha candidate;
2. percentage change relative to the selected convention;
3. signed residual and standardized residual against the central value and quoted uncertainty of each paper-cited measurement.

The residuals are descriptive one-input-at-a-time comparisons. They are not combined into a likelihood, posterior probability or model score.

## Results

| S9 convention | Inverse candidate | Relative to selected |
|---|---:|---:|
| Selected convention | 137.035999190 | 0.000000% |
| Ends swapped | 135.894237395 | −0.833184% |
| Both exchanges at qubit end | 146.523997545 | +6.923727% |
| Both exchanges at qutrit end | 127.535742249 | −6.932672% |
| Read exchange where letters sit | 139.030085459 | +1.455155% |
| Qubit-qubit records count as moved | 134.485471805 | −1.861210% |
| Shared qutrit copies treated separately | 112.422696872 | −17.961194% |
| Ignore record's own sign | 139.712642718 | +1.953241% |
| Commutator records survive X only | 138.347888397 | +0.957332% |
| Keep both commutator sums and differences | 132.738534414 | −3.136012% |
| No commutator records | 141.621038704 | +3.345865% |
| Born weights k rather than √k | 97.504702194 | −28.847381% |
| Count read ends rather than charge units | 70.189827512 | −48.780008% |
| Normalize by 172 records rather than N | 0.757786518 | −99.447016% |
| No weights | 180.837209302 | +31.963287% |
| Smallest readable configuration | 3.534622399 | −97.420661% |
| Two (2,3) reads at shared qubit with unread (2,3) link | Not evaluated by author | — |
| Other configurations in the configuration table | Not evaluated by author | — |

The paper notes that two variants are within 1% of the selected *model output*: ends swapped (−0.833184%) and commutator records survive X only (+0.957332%). This says only that those convention changes move the computed number modestly relative to the selected formula.

It does **not** mean they also match experiment. Their inverse values are about 135.8942 and 138.3479, respectively. Against the paper-cited direct measurements, their residuals range from tens to over one hundred million quoted standard uncertainties. The nearest selected candidate has the paper's quoted residuals: +1.571σ (electron g−2), −1.494σ (Rb recoil), +5.317σ (Cs recoil). CODATA 2022 is +0.598σ, but it is an adjusted recommended value, not an independent experiment alongside the inputs.

## Interpretation

The S9 table itself supplies the author's reasons for excluding each alternative (end rule, shared-qudit rule, record-sign condition, two-point/readout definition, or charge normalization). This audit preserves those reasons but does not independently prove every axiom-to-rule bridge.

Two distinct questions must not be conflated:

- **Internal convention sensitivity:** how much does the finite model's output move when one of the listed rules is changed?
- **Empirical adequacy:** how does that changed output compare with measured alpha values and their uncertainties?

The two “within 1%” alternatives are close to the selected *model output* but nowhere near the quoted experimental determinations. This is not evidence of p-hacking, dishonesty or misconduct; it is a finite sensitivity result over the alternatives the authors chose to tabulate.

This audit does not establish whether the convention selection was made before or after inspecting alpha. It does not explore arbitrary alternative axioms, derivations, configurations or all possible priors. It does not prove the selected model's physical premises, photon identification, equivalence to QED or equality with alpha(0).

## Reproducibility

Local standard-library validation:
- 8/8 unittest checks passed.
- 8/8 pytest checks passed.
- Python compileall passed.
- Deterministic report generation confirmed.

Local working-copy SHA-256:
- s9_sensitivity.py: 6a6299299315276c0bc572b5fcbafdebe97c4256dae9dc18c6923dcdfc17cf23
- test_s9_sensitivity.py: 90f5ab0dca2d3694424a4064370da4ebe39d4565cf568f7e1208a3f6e8980359
- s9-sensitivity-result.json: 0d6a8b936028e8daf38a6ab80c51681ce1126cfa2bcf1430d9dfcf59ae11c0d8

These checks were run on the local working-copy files. Exact branch CI is still a separate qualification gate.

## Next gates

1. Reconstruct the complete Supplement S9 choice space from underlying axioms/definitions rather than only the printed one-at-a-time alternatives.
2. Independently verify the premises that exclude the two near-output convention variants, without using alpha as an exclusion criterion.
3. Record a provenance chronology or preregistration showing when model choices were fixed relative to the measured alpha inputs.
4. Generate at least one new, risky, quantitative prediction outside the alpha statistic, preregister it, and compare with an independent measurement.
5. Execute the pinned Lean 4.35.0 artifact and compare its source/result digest with the independent implementation.
