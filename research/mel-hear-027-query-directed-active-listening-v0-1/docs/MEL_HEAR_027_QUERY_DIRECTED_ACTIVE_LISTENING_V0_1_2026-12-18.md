# MEL-HEAR-027 — Query-directed active listening benchmark protocol v0.1

**Status:** synthetic reference evaluator and protocol; not real-audio qualified.

## Question

Does choosing the next observation for the queried musical property outperform choosing the observation that most reduces uncertainty about all latent source explanations?

We test this using a finite model class shared by every policy. An action may be informative about sources while irrelevant to the requested property. Conversely, a cheap measurement may settle the property without reconstructing every source.

## Formal contract

Let H_t be the admissible hypothesis set after exact evidence history e_1:t, and let q be the user query. The query's identified set is:

V_t(q) = { q(h) : h ∈ H_t }.

For finite categorical values, the ambiguity pair count is A(V)=|V|(|V|-1)/2. This is not Shannon entropy and does not assign unjustified probabilities. For numerical/continuous values, a later version must specify a query-specific metric, tolerance and ontology; it must not silently bucket values.

For a candidate action a and outcome y, a set-valued forward contract gives H_{t+1}(y,a). A robust policy minimizes the maximum A(V_{t+1}) over possible outcomes. It uses no prior or probability.

A calibrated policy requires P(y | h, a, e_1:t) for the exact ordered history. With prior P(h | e_1:t) and an explicit query-value loss matrix L(d,q(h)), its Bayes decision risk is:

R_t(q) = min_d Σ_h P(h | e_1:t) L(d,q(h)).

The expected posterior risk is computed over action outcomes using the conditional outcome model, and EVSI(a)=R_t(q)-E_y[R_{t+1}(q|y,a)]. Expected risk reduction and expected identified-set reduction are separate fields. Latent-hypothesis entropy reduction is retained only as a diagnostic baseline.

The v0.1 implementation selects the greatest positive EVSI among actions that pass rights, evidence, exact-history, calibration and resource gates. It only models one-step decisions; multi-step scheduling belongs to the sequential resource controller.

## Frozen synthetic challenge

Eight hypotheses represent four pitch-present and four pitch-absent explanations. A source-attribution measurement partitions them into four pairs, each containing one pitch-present and one pitch-absent hypothesis. A direct pitch observation partitions them into the pitch-present and pitch-absent quartets.

Under a uniform prior:

| Candidate | Latent entropy reduction | Expected query Bayes risk after | EVSI | Query resolved? |
|---|---:|---:|---:|---|
| Source attribution | 2 bits | 0.5 | 0.0 | No |
| Direct pitch probe | 1 bit | 0.0 | 0.5 | Yes |

The global entropy policy prefers source attribution. The query-directed policy prefers the pitch probe. The robust version reaches the same decision without a prior or probabilistic outcome model, using only the action's set-valued outcome contract.

This intentionally constructed counterexample is a proof that the two objectives can disagree, not evidence that a production model has achieved any accuracy.

## Required comparator set for real-audio qualification

1. No additional measurement.
2. Global latent entropy reduction.
3. Fixed action order / fixed measurement schedule.
4. Random feasible action selection.
5. One-step EVSI under a matched loss function and calibrated outcome model.
6. History-conditional sequential EVSI from MEL-HEAR-024 / MEL-HEAR-018.
7. Robust worst-case query ambiguity reduction.
8. Exact query-directed oracle on synthetic finite cases.
9. Human-directed measurement choice on a blinded, independently adjudicated subset.

All policies receive the same initial waveform, candidate actions, action costs, rights constraints, model class, time support, and resource budget. The human baseline must include annotator expertise, time and disagreement; it is not assumed perfect.

## Metrics

- Query-specific identified-set exact match and ambiguity reduction.
- Expected and worst-case residual ambiguity.
- EVSI and realized reduction in pre-registered downstream decision loss.
- Policy regret versus exact query-directed oracle.
- Predicted-versus-achieved ambiguity reduction and decision-risk calibration.
- False-singleton and false-abstention rates.
- Query resolution per millisecond, compute unit, MiB, energy and human-minute.
- Fraction of selected actions reducing latent entropy without changing the queried property.
- Fraction of already-identified queries that correctly select no further measurement.
- Dependence inflation from marginal versus history-conditional evidence fusion.
- Action evidence completeness and exact-source lineage substitution rate.
- Out-of-domain and no-feasible-action correctness.

## Prospective gates (not current results)

- 100% exact agreement with the finite oracle on deterministic fixtures.
- Zero actions when the query is already identified and no independent audit is requested.
- At least 20% lower downstream decision risk than global latent-entropy selection on a preregistered query-misalignment cohort at equal resource cost, with no increase in false-singleton claims.
- Zero marginal-independence fusion in a history-conditional task.
- 100% traceability from executed action to source, sample support, implementation, configuration, calibration, authority and result receipts.
- At least one real cohort where a cheaper non-separation observation resolves the query at least as well as a separator.
- At least one correct no_action, already_identified, and not_estimable decision.
- Confidence intervals reported by performer, work, source, room and acquisition chain; no random-clip-only split.

## Split and leakage controls

Hold out performer, source work, instrument/source identity, room/acquisition chain and production condition in crossed or blocked splits. Keep stems from one mixture in one split. Keep original track identity and metadata hidden where the task is perceptual. Freeze source, sample clock, crop, channel map and exact analysis support. Include controlled interventions and sham controls; a sham must not be treated as a positive action merely because its artifact digest exists.

## Qualification boundary

A policy result is conditional on the model class and the action-outcome law. An integrity digest binds the bytes that were declared; it does not authenticate their source or establish that the calibration report is sound. A positive query certificate does not show that the finite model class spans all physical explanations. Real qualification requires independent PCM forward-model checks, calibration review, human listening validation and matched-budget external baselines.
