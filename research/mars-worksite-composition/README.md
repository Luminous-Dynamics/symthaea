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
