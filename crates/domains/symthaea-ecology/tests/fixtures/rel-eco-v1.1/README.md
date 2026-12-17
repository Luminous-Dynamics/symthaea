# REL-ECO observation fixtures v1.1

These files are synthetic contract fixtures only. They are not biological records, field evidence, or examples of real taxonomic observations.

## Expected schema outcomes

| Fixture | Expected |
|---|---|
| observed-pollination.json | valid |
| observed-nondetection.json | valid; must not be interpreted as absence |
| inferred-parasitism.json | valid; inferred is not observed |
| simulated-host-parasite.json | valid; simulation is not field evidence |
| forecast-pollination-link.json | valid; forecast must be scored against later observations |
| observed-provisional-taxon.json | valid; taxonomic uncertainty remains visible |
| invalid-status-mismatch.json | invalid; evidence class and status disagree |
| invalid-zero-effort-nondetection.json | invalid; a non-detection requires positive effort |

The v1.1 schema only validates structure and declared consistency. Additional semantic checks are required for duplicated taxa, participant references in effect estimates, source licenses, digest syntax, valid time, site/protocol comparability and causal interpretation.

A survey non-detection does not establish local absence, extinction or interaction probability zero. Absence models require repeated detection histories and a declared observation model.
