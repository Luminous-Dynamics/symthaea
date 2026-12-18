# MEL-HEAR-027 — Query-directed active listening v0.1

This evaluator chooses the next measurement for a particular musical question. It is deliberately not a new source-separation model, posterior engine, source/event graph, or action authorization service.

The dependency on MEL-HEAR-026 is intentional: the policy consumes its finite hypothesis class and query-specific identified set, so it does not silently redefine which explanations are admissible.

The broader competitive context, current research baselines, fairness controls and proposed performance gates are documented in [the Melothaea field comparison and benchmark programme](../../../../docs/research/MELOTHAEA_FIELD_COMPARISON_AND_BENCHMARK_PROGRAM_2026-12-18.md).

## The central test

A synthetic recording has eight admissible explanations. Four contain a 440 Hz pitch event and four do not. Two candidate measurements are available:

- **Source separation / attribution:** tells the system which source family produced part of the signal. It reduces latent-hypothesis entropy by 2 bits, but each possible outcome still includes both pitch-present and pitch-absent hypotheses. It does not answer the user's pitch question.
- **Direct pitch probe:** leaves four source explanations indistinguishable, reducing latent entropy by only 1 bit, but every possible outcome determines whether the pitch is present. It resolves the query.

The evaluator is expected to choose the direct probe. This is a constructed, exact finite counterexample to the assumption that maximal latent entropy reduction is always the best next action. It is not an audio-model result.

## Policy modes

### calibrated_evsi

Uses a prior over the admitted finite hypotheses, a per-action likelihood table, an explicit query-value loss matrix, and an external calibration receipt. Every action's likelihoods must sum to one for each hypothesis. The calibration receipt must state history_conditional and bind the exact ordered evidence-history digest. Marginal or differently conditioned likelihoods are rejected.

The evaluator reports query-level Bayes risk before and after the action, expected value of sample information (EVSI), expected and worst-case residual query ambiguity, resolution probability (only for an exhaustive declared model class), latent-hypothesis entropy reduction as a diagnostic baseline, and normalized resource cost. The prior must be strictly positive for every admitted hypothesis: a zero prior is not allowed to turn a still-admissible physical explanation into a false identification claim. Among in-budget, rights-cleared candidates it selects the largest positive EVSI; costs are a deterministic tie-break. This v0.1 does not claim to solve a multi-action constrained scheduling problem.

The loss matrix is explicit. The binary fixture uses ordinary 0/1 classification loss, but a real application must declare the task's own loss semantics. EVSI is not inferred from model confidence alone.

### robust_worst_case

Uses no prior, no likelihood table, and no probabilistic calibration. For each action outcome it receives the subset of currently admissible hypotheses consistent with that outcome. The union of those subsets must cover the current admissible set. The policy chooses an action that strictly reduces the worst-case query ambiguity. It does not produce expected gain or EVSI.

## Fail-closed outcomes

- already_identified: the query is invariant across all admissible hypotheses in an exhaustive declared class; no measurement is selected.
- unresolved: a singleton appears only in an incomplete candidate set; it is not upgraded to identification.
- not_estimable: no hypothesis passes the declared compatibility rule.
- no_action: no action is rights-cleared, in budget, history-bound, calibrated (where required), and useful for the query.
- selected: one admissible measurement plan is returned. This does not execute or authorize it.

Action records bind query, exact history, audio bytes, model class, implementation, configuration, analysis support, outcome model, and rights status. The SHA-256 outcome-model digest detects changes to the declared outcome/calibration table; it does **not** authenticate the producer or prove that calibration is sound. A trusted caller must verify the referenced calibration and authority receipts before admitting a real action.

## Frozen fixture result

The seven-case input is regenerated deterministically and pinned by the SHA-256 manifest in fixtures/policy-input-v0.1.sha256. The report is recomputed and checked against compact, committed assertions in fixtures/golden-assertions-v0.1.json rather than a manually copied output snapshot. The current scenarios contain:

- 2 selected measurement plans (one probabilistic, one robust);
- 1 already-identified query with zero measurement cost;
- 2 no-action cases (infeasible resources/rights, and a history-mismatched outcome model);
- 1 incomplete candidate set correctly left unresolved;
- 1 not-estimable case.

In the main counterexample, source separation obtains 2.0 bits of latent entropy reduction but EVSI 0.0; the direct pitch probe obtains 1.0 bit of latent entropy reduction but EVSI 0.5 and resolution probability 1.0. The query policy picks the direct probe, while the global-entropy baseline picks source separation.

These are exact synthetic calculations, not human listening results, real recording performance, or a comparison with commercial separators.

## Reproduce

    python -m pip install -r requirements-ci.txt
    python generate_fixtures.py --out /tmp/mel-hear-027-generated
    python policy.py /tmp/mel-hear-027-generated/policy-input-v0.1.json --out /tmp/mel-hear-027-report.json
    python -m unittest discover -s tests -v

The exact-head GitHub workflow repeats the tests, regenerates the input and verifies its SHA-256, recomputes the report, checks every golden assertion, and validates the generated input and report against both Draft 2020-12 schemas.

## Out of scope / next qualification gates

1. No acoustic forward model or PCM measurement is run here. Query identifiability is inherited from MEL-HEAR-026's finite synthetic model class.
2. Calibration artifact digests are references, not signatures or calibration proofs. Real likelihoods must be independently evaluated on held-out, history-conditioned outcomes with reliability curves and uncertainty intervals.
3. The one-step policy does not model correlated measurement acquisition as a joint sequence itself. It requires conditional-on-history likelihoods so a downstream sequential controller can compose it with MEL-HEAR-024 / MEL-HEAR-018 without multiplying marginal likelihoods.
4. The robust outcome subsets are supplied by the action model. Real deployment needs a validated forward model or explicit set-valued outcome bounds.
5. Human-directed review is not modelled as a magic oracle. Its latency, expertise, annotator disagreement, and reference reliability must be costed and measured.
6. No real SAM Audio, Demucs, DeFormer, or other separator is executed by this fixture. The MEL-HEAR-025 transfer benchmark owns those measured comparisons.

The next step is to adapt this policy to the qualified MEL-HEAR-026 hypothesis engine, MEL-HEAR-024 exact-history likelihood/updates, MEL-HEAR-025 action receipts, and MEL-HEAR-018 resource scheduler. It must remain a planner, not a permission grantor.
