# MEL-HEAR-025 — separator-to-musical-claim transfer benchmark v0.1

**Status:** deterministic synthetic generator and independent claim scorer authored; real separator/model comparisons not yet run.

This first runnable slice isolates a missing question in current music separation evaluation: does an estimated stem support a correct, calibrated, temporally grounded musical claim? It compares three pathways using the same source-specific query:

1. `oracle_stem` — the known target source;
2. `mixture` — the original mixture, without separation;
3. `estimated_stem` — a deliberately synthetic, controlled failure-injection signal.

The generated estimate is a **synthetic failure-injection proxy**, not output from SAM Audio, DeFormer, Demucs, or any neural separator. It tests the scorer against leakage, omission, and non-identifiability before external models are evaluated. The `estimated_stem` slot can be replaced by a real separator artifact using `attach_estimate.py`.

## Run

```bash
python3 generate.py --out /tmp/mel-hear-025
python3 -m unittest discover -s tests -v
```

The generator writes a content-addressed manifest and small PCM16 mono WAV artifacts. The scorer accepts a prediction run bound to the exact manifest and exact analysis-audio digest for each case/pathway:

```bash
python3 score.py /tmp/mel-hear-025/manifest.json predictions.json \
  --artifact-root /tmp/mel-hear-025
```

A prediction run must provide exactly one result for every case × pathway pair. Missing, duplicate, unknown, substituted, corrupted, out-of-range, or mismatched audio evidence rejects the entire run. The scorer reports decision-confidence Brier/ECE, false-unique claims on ambiguous cases, and a paired transfer penalty computed only over the same cases whose oracle and candidate references are both known.

To attach a real separator output for one case, first generate the corpus, then:

```bash
python3 attach_estimate.py /tmp/mel-hear-025/manifest.json MEL025-001 \
  /path/to/separator-output.wav --out-name MEL025-001.external.wav \
  --producer-sha256 <checkpoint-or-binary-sha256> \
  --configuration-sha256 <canonical-config-sha256> \
  --prompt-sha256 <prompt-or-explicit-no-prompt-sha256> \
  --out-manifest /tmp/mel-hear-025/manifest-with-separator.json
```

This records input-mixture lineage and producer/config/prompt digests. It does not prove the separator actually executed; use action-execution and observation receipts for that stronger claim.

## First synthetic cases

- identifiable target event with a spectrally distinct distractor and controlled leakage;
- absent target with the queried pitch present in a distractor, making source attribution ambiguous from the mixture;
- two target occurrences, with the second suppressed in the synthetic estimated-stem proxy;
- exact same-pitch unison where source identity is non-identifiable.

## Scored dimensions

- known-case decision coverage and selective risk;
- false-unique claims on ambiguous / not-estimable references;
- waveform SI-SDR (where the target is non-silent), separately from claim correctness;
- event interval precision, recall, F1, and matched IoU;
- exact occurrence-count cases;
- decision-confidence Brier score and ten-bin ECE on resolved cases;
- transfer-penalty comparison only on paired cases that have known references in both pathways.
- paired decision-risk difference versus the oracle pathway.

A controlled same-pitch-unison fixture demonstrates why these must remain separate: its estimate obtains high SI-SDR because it is a scalar multiple of the target waveform, yet source attribution remains non-identifiable.

The report intentionally does not claim human-perceptual quality, generalization, source authenticity, or external-model superiority. Interval metrics are not substitutes for scene-graph or source-grouping evaluation; those remain owned by MEL-HEAR-016/017.

## Protocol boundaries

- Synthetic test material is generated locally and contains no third-party recordings.
- The scorer treats reference status as path-specific: an oracle stem can expose an event that is not identifiable from the mixture.
- `ambiguous` and `not_estimable` are not relabelled as negative.
- SHA-256 checks establish integrity relative to the manifest, not who created an artifact or whether a model actually ran.
- The run-level model and configuration digests are declarations; production ingestion must resolve them and verify execution receipts through the action-bound evidence layer.

## External comparator plan

Use MUSDB18(-HQ) for the four-stem separation track, Slakh2100 for synthetic MIDI-aligned multi-instrument events, and MoisesDB for beyond-four-stem research where its CC BY-NC-SA 4.0 terms are compatible with the exact intended use. Dataset rights must be independently audited before use. Keep training data, calibration data, and locked source-master test groups disjoint. Compare SAM Audio, DeFormer, Demucs-family models, and transparent no-separation/oracle baselines at matched compute budgets and exact input prompts.

The benchmark deliberately separates source-separation metrics (SI-SDR/cSDR, leakage, completeness, transient preservation) from downstream musical claims (event presence, pitch, temporal support, and property-relative identity). Improving one does not imply improving the other.


## 12-target shared-mixture extension (MEL-HEAR-028)

The current synthetic generator also emits a 12-target source-role cohort:
- twelve target-role queries are derived from one shared PCM mixture and all repeat the same mixture digest;
- every target view has its own oracle, distractor and estimated output artifact;
- two role IDs are deliberately co-linear (same frequency, onset, duration, envelope and phase), so source identity is non-identifiable even though the estimated output has very high SI-SDR;
- one target has a repeated event intentionally suppressed by the estimated-stem proxy;
- selected estimated outputs contain controlled leakage from a neighboring target.

The twelve roles are deterministic harmonic source signatures, not realistic instrument recordings. Their labels align the test shape to a twelve-output workflow; they do not simulate instrument timbre or prove a DeFormer/SAM Audio capability.

The four-case v0.1 manifest and demo score remain the default frozen output. The expanded cohort is opt-in with `--include-multitarget`, so existing v0.1 reference fixtures remain byte-for-byte comparable.

The score report now includes:
- cohort characteristics: total case count, unique source-group count, maximum cases per group and target-role case counts;
- paired decision-risk delta versus the oracle;
- paired event-interval recall delta versus the oracle on the oracle's target intervals.

**Important statistical boundary:** the twelve target views share one source master and therefore count as one source-group cluster, not twelve independent recordings. This fixture is useful for structural negative controls and exact lineage tests, not population confidence intervals or generalization claims.

The benchmark targets are aligned with the current external separation frontier:
- SAM Audio (ICML 2026): flexible text/visual/temporal prompting for general audio separation — https://proceedings.mlr.press/v306/shi26u.html
- DeFormer (2026-12-16): twelve instrument-group targets and reported held-out cSDR — https://arxiv.org/abs/2612.27220

Signal reconstruction, source identity, musical-claim correctness, temporal omission and calibrated abstention remain separate outcomes.


## Independent synthetic master-group conformance (MEL-HEAR-029)

`--include-multi-master` creates twelve deterministically varied synthetic source masters, each with:
- its own shared mixture artifact and SHA-256 digest;
- a unique source_group_id and output_set_id;
- all twelve declared target roles, each with oracle/distractor/estimated outputs;
- the exact co-linear source-ambiguity negative control and controlled repeated-event/leakage cases.

The twelve master groups vary source frequency, event offset and phase, but they remain synthetic deterministic fixtures. They test complete-output-set validation, distinct lineage and source-group aggregation. They do **not** count as twelve independently recorded songs or support real-world population inference.

The score report must show 12 target queries per master and retain source_group_id as the primary independent unit. A future rights-cleared confirmatory cohort should use at least 30 independent masters for a pilot and target 100+ for a more stable cluster-level evaluation, with separate source-work holdout.
