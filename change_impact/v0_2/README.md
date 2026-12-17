# PDOM v0.9 — governed evidence and change-impact kit

This subpackage contains the v0.9 governance-gated dependency impact evaluator, schemas, synthetic approval/model/change fixtures, stress benchmark and adversarial tests.

## Run

Requires Python 3.11+ and the optional jsonschema dependency for schema tests.

    python3 -m pip install -r change_impact/requirements.txt
    python3 -m unittest discover -s change_impact/v0_2/tests -v
    python3 change_impact/v0_2/bench_change_impact_v0_2.py

The evaluator requires explicit external pins for the model and approval record and a timezone-aware evaluation time. PINS.sha256.synthetic.json exists for local deterministic reproduction only; because it is stored with the fixture files, it is not an independent trust anchor.

## Safety of claims

A successful result means only IMPACT_ANALYSIS_COMPLETE_NOT_REQUALIFIED. A claim unaffected by a declared change is marked UNCHANGED_BY_DECLARED_CHANGE_NOT_REQUALIFIED, never still qualified. Unknown change paths block all claim judgments.

Reviewer and signature references are not cryptographically authenticated. The dependency model may be wrong or incomplete; a well-formed but incorrect digest-pinned model can still produce a false-unaffected classification. This limitation is deliberately covered by a negative test.

The package does not requalify equipment, materials, processes, safety, product performance or production release.
The governed change receipt binds both the exact source change-event digest and the normalized internal projection digest as separate fields.
