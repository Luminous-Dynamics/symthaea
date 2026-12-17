# Branch-unlock v1 synthetic fixture

This directory contains a public candidate-visible finite decision task and its structural episode manifest.

## Files

- candidate_bundle.json — public hypotheses, loss table, legal protocol states, action offers, payload hashes and component-wise budget.
- research_state.json, evidence_prefix.json, source_manifest.json — synthetic public context commitments.
- method_spec.json, output_schema.json, scoring_protocol.json, stopping_rule.json — frozen fixture-level task contracts.
- episode_manifest.json — binds the candidate packet, public context, method/output/scoring/stopping commitments, environment/budget envelope and evaluator-only digest commitments.

## Evaluator boundary

The manifest includes **placeholder digest commitments only** for the evaluator goal, adjudication rubric and sealed split. Their preimages are deliberately not stored in this public PR or this directory. No independent evaluator custody, hidden-truth service, signed verdict, agent execution, authenticated replay or scientific adjudication has been implemented by this fixture.

Do not infer an evaluation result from the fixture. It is a synthetic schema/wiring control. The candidate-visible packet exposes the possible hypothesis set and terminal loss table, but not which hidden state (if any) an eventual separately controlled evaluator would instantiate.

## Intended controls

- Branch probe reveals one of two support sets and enables only its branch-specific follow-up.
- Follow-up resolves a decision-relevant residual class.
- Nuisance probe has four equiprobable outcomes but identical support under every hypothesis: outcome entropy is 2 bits while information about the hypothesis is zero.
- Declared experiment and compute budgets allow the branch-plus-follow-up path but not nuisance-plus-two-stage probing.
