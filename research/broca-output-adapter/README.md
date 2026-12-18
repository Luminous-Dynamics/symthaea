# Broca output adapter v0.1

**Status:** fail-closed adapter and synthetic integration tests. It does not itself parse language or certify model semantics.

## Why this boundary exists

The current Broca StructuredDecoder creates a deterministic NSM role/filler molecule from thought channels. Its current slots include values such as AGENT:I, ACTION:THINK, and PATIENT:SOMETHING. Those are abstract semantic primes, not extracted real-world entities or event arguments.

The adapter deliberately does not convert those primes into person names, objects, or predicates. A separately qualified proposition parser must emit a normalized semantic_frame sidecar, tied to the exact generated text by SHA-256. Gold frames are supplied separately and must be keyed by the same case IDs and source groups.

The decoder's confidence/coherence values are retained with an _uncalibrated suffix. They are not copied into the scorer as probabilities.

## Inputs

1. The JSON report produced by broca-decoder-ab.
2. Gold JSONL records with case_id, source_group_id, gold_frame, and optional split (train/dev/validation/val/test). When split is supplied, every gold record must include it; the adapter preserves it in the scorer dataset so source-group leakage checks can run.
3. Proposition JSONL records with case_id, source_text_sha256, parser: {name, version}, and semantic_frame.

The adapter verifies exact case-set equality, uniqueness, parser identity, frame field presence, and exact output-text hash matching. It fails closed on missing or mismatched sidecars. Optional split labels are passed through from independent gold metadata; partial split metadata and unknown split labels are rejected.

## Run

From the repository root:

~~~bash
python3 research/broca-output-adapter/adapt_broca_report.py \\
  --report /tmp/broca-decoder-ab.json \\
  --gold /tmp/broca-gold.jsonl \\
  --propositions /tmp/broca-propositions.jsonl \\
  --decoder structured \\
  --out /tmp/broca-gsem-adapted.json

python3 research/broca-semantic-scorer/score_semantics.py \\
  --cases /tmp/broca-gsem-adapted.json
~~~

Use --decoder direct to adapt the direct-generation branch instead of the structured translator output.

## Local validation receipt

- The original nine unit tests passed before the split-metadata additions. Three split-metadata and four malformed-input regression tests were added, bringing the adapter suite to 16 tests; all 16 pass locally, including CLI execution.
- Tests cover exact source-text binding, duplicate IDs, incomplete case sets, missing parser metadata, missing propositions, and preservation of NSM prime roles.
- The integration fixture is synthetic. No actual Broca model report or proposition parser was run in this environment.

## Next qualification

- Connect a pinned proposition parser to actual direct/structured Broca text.
- Add independently adjudicated gold frames with source-group-disjoint splits.
- Measure parser error separately from Broca generation error.
- Add multi-event matching, coreference, uncertainty calibration, and human adjudication.
- Only then call this a measured Broca semantic benchmark.
