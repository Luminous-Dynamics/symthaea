# ORSE-14 / Observer Dynamics v0.6 — history-conditional evidence

**Date:** 17 December 2026  
**Implementation:** [PR #14514](https://github.com/Luminous-Dynamics/symthaea/pull/14514)  
**Parent evaluator:** [PR #14448](https://github.com/Luminous-Dynamics/symthaea/pull/14448)  
**Related research:** [Symthaea #14426](https://github.com/Luminous-Dynamics/symthaea/issues/14426), [Symthaea #14429](https://github.com/Luminous-Dynamics/symthaea/issues/14429), [Mycelix #6917](https://github.com/Luminous-Dynamics/mycelix/issues/6917)

## Why this increment exists

A measurement is not automatically an independent fact. An STFT, CQT, embedding, separator output, human review, cached analysis, or second report may be a deterministic or noisy transformation of the same source material. Multiplying their marginal likelihoods as though they were conditionally independent can create artificial certainty and overstate the expected value of the next experiment.

The required sequential update is:

\[
P(y_t \mid h, a_t, \mathcal{H}_t),
\qquad
P(h \mid \mathcal{H}_t,y_t,a_t)
\propto
P(y_t \mid h,a_t,\mathcal{H}_t)P(h\mid\mathcal{H}_t).
\]

Here \(h\) is a candidate hypothesis, \(a_t\) is the measurement action, and \(\mathcal{H}_t\) is the exact ordered history available before the measurement. The same conditional outcome model must later be used for posterior updates and sequential EVSI. A provenance digest is useful lineage evidence; it is not itself proof of statistical independence.

## Implemented v0.6 scope

The additive `research/decision-predictability-benchmark/src/history.rs` module provides a finite categorical reference implementation:

- rows bind a channel identifier and exact ordered observation prefix to a complete per-state outcome distribution;
- posterior likelihood accumulation uses log space and log-sum-exp normalization;
- duplicate rows, duplicate outcomes, unknown state IDs, missing probabilities, invalid probabilities, non-normalized outcome mass, impossible observations and unmodeled prefixes return typed errors;
- there is no silent fallback to independent marginal multiplication;
- per-field and aggregate row/prefix/likelihood-cell limits bound the tabular representation;
- the existing `EvaluatorWorld`, `evaluate_candidate` and one-step EVSI path are unchanged.

**Important boundary:** the current v0.6 table keys on channel ID plus exact history. It is an evaluator primitive, not yet a full action-receipt contract. Before planner integration, the next revision must bind the selected action ID, action parameters/configuration digest, measurement-model digest and evidence-lineage receipt to each row. The action chosen by the agent must not accidentally be counted as a new observation about the hidden state. Event time, observation time, arrival time and calibration validity must remain separate.

## Independent known-answer controls

The Python standard-library reference and frozen output live beside the Rust implementation under `research/decision-predictability-benchmark/reference/`.

1. **Copied-report control.** With prior 0.5/0.5, the first report has likelihood 0.9 under A and 0.1 under B. A second report is a deterministic mirror conditional on the first. The correct posterior remains 0.9/0.1. Treating the mirror as an independent report would give A approximately 0.987805, an unjustified confidence increase.
2. **Fresh-measurement control.** A new conditional measurement with 0.9/0.1 likelihood updates the posterior to 0.9/0.1 from an uninformative starting observation.
3. **Post-capture drift control.** In the specified binary model, historical-report-only observation laws have total-variation distance 0 between drift/no-drift hypotheses; adding a 90%-accurate fresh current-state anchor produces TV distance 0.128. This is an exact finite synthetic example, not a general causal-identification theorem.
4. Rust tests additionally cover missing prefixes, duplicate keys, normalization, impossible sequences, history-order substitution and long-history numerical stability.

## Limits and next integration steps

The exact-prefix representation grows with history length and is deliberately bounded. It is not suitable as an unbounded production memory format. A larger-scale implementation should use a separately qualified sufficient-state representation or parameterized conditional model, with explicit approximation error and OOD behavior.

The next implementation stages are:

1. **Action-bound conditional model:** bind action identity, parameters, model digest, lineage, calibration scope and the exact prior observation/action history.
2. **Sequential EVSI adapter:** compute \(P(y\mid h,a,\mathcal{H})\), posterior updates, and expected downstream decision loss from the same model; never combine independent marginal likelihoods as a fallback.
3. **Unknown-dependence path:** use the bounded coupling oracle from #14448 or a declared robust ambiguity set when conditional models are absent or weakly identified; otherwise abstain.
4. **Evidence lineage composition:** reuse Mycelix #6917 instead of creating a second provenance graph. Missing lineage must remain UNKNOWN, not INDEPENDENT.
5. **Model-adequacy controls:** test OOD, common-mode bias, delayed labels, selective sampling, calibration drift and unmodeled alternatives independently of nominal normalization.
6. **End-to-end scientific episodes:** connect to the existing SDCB / ORSE benchmark programme only after the primitive passes exact-head unit tests and independent numerical review.

## Claim ceiling

This increment demonstrates a bounded conditional-evidence update and a synthetic anti-double-counting regression. It does **not** establish real-world likelihood calibration, causal identification, scientific discovery, production decision safety, consciousness, or superiority to state of the art. The eight Rust unit tests and Python reference are different checks; Python success does not substitute for Rust build/test/Clippy. A queued or skipped workflow is not a pass.


## Versioned fixture corpus

A language-neutral five-case JSONL corpus is now in `reference/history_dependence_v0_1/` with a versioned manifest and README. It covers deterministic duplicate evidence, shared-noise/common-mode dependence, conditionally independent complementary measurements, unmodeled history, and zero-likelihood observations. The independent Python test reads the corpus and checks both posterior known answers and the fail-closed cases. The corpus is a deterministic software benchmark fixture, not a real sensor dataset.
