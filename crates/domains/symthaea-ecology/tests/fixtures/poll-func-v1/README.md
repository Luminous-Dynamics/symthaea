# POLL-FUNC-001 synthetic fixtures

All records are synthetic and contain no real species, farm or crop measurements.

- `camera-flower-landing.json`: machine-detected flower landing; pending human review; no pollen-delivery or function claim.
- `expert-stigma-contact.json`: expert-verified observed stigma contact; still not proof of pollen deposition.
- `stigma-pollen-count.json`: separately measured pollen count at a stigma sample.
- `nut-set-fraction.json`: separately measured raceme-level nut-set outcome with numerator and denominator and farm clustering.
- `invalid-effective-pollination-stage.json`: invalid event-stage negative control; event records cannot assert effective pollination.
- `invalid-nut-set-fraction-no-denominator.json`: invalid functional-measurement negative control; fractions require numerator and denominator.

A sensor gap is not represented as an event row. It belongs in the survey-effort / deployment ledger so that missing capture does not become ecological non-detection. A pollen count is not automatically compatible pollen, fertilization or a crop outcome. A nut-set measurement linked to a visit is not an intervention effect absent a suitable experimental design.
