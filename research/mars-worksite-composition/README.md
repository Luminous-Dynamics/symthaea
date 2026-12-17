# Mars worksite composition v0.1

This is a read-only, synthetic mission-manifest and event-trace audit for Symthaea issue #14518.

It composes:
- Symthaea ROB-SPEC #6033, ROB-TOOL #6038 and ROB-CELL #6039;
- Symtropy scenario identity #1595, accepted construction output #3605, construction-robot endurance #3628 and mission-stage evidence #5657;
- Symtropy mission commissioning #8164 and repair/local-manufacturing #8172.

It does **not** create a fleet scheduler, planner, runtime, simulator, safety authority or actuation path.

Run:

```bash
python -m unittest discover -s research/mars-worksite-composition -p 'test_*.py' -v
```

The JSON Schema is Draft 2020-12. CI validates the fixture and runs the dependency-free audit tests. The fixture is synthetic and has no real Mars coordinates or physical capability claims.

Important invariant: `robot_claim_complete` is not accepted output. An `independently_accepted` task requires qualified platform capability, current tool configuration/calibration, observed postconditions, inspection evidence, and a distinct independent acceptance event bound to the evidence reference.

Controller-visible observations and evaluator-only truth remain separate. This is structural contract evidence only.


## Benchmark-validity layer

Every scenario manifest now binds its evaluation split, source-lineage group, independent experimental-unit ID and whether the policy was tuned on that exact scenario. Held-out test scenarios used for tuning are rejected. Apply the wider [ROB-BENCHMARK-VALIDITY-001 #11775](https://github.com/Luminous-Dynamics/symthaea/issues/11775) requirements for probe baselines, paired/cluster-aware analysis, hidden challenge sets and full failed/unknown/censored denominators before any superiority claim. The June 2026 CoRL audit, "What Are We Actually Benchmarking in Robot Manipulation?" (arXiv:2606.04233), identifies shortcut solvability, statistical significance, creeping overfitting and data-source dependence as distinct benchmark-validity failure modes: https://arxiv.org/abs/2606.04233.
