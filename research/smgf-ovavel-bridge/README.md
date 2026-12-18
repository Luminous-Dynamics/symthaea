# SMGF OV-AVEBench manifest bridge v0.1

**Status:** pinned manifest audit and evaluation contract. It does not download media, run a model, or claim an SMGF benchmark score.

## Why this benchmark

OV-AVEBench is a relevant external test for the *front half* of event fusion: detect whether an event is jointly audible/visible in each ten-second video, localize it over ten one-second segments, and select its event class from an open vocabulary. The official metadata has columns \`split,cls_name,cls_type,vid_name\`. The annotation JSON is keyed by video ID and stores \`category\` plus a JSON-encoded ten-bit \`label\` string.

The checked upstream snapshot has 24,800 unique video IDs and 24,800 annotation records. Exact joins and category matches hold. Splits contain 13,182 train, 5,798 validation, and 5,820 test videos. Training uses 46 \`close\`/seen classes; validation and test each contain all 67 classes, including 21 \`open\`/unseen classes. Metadata and annotation source Git blob SHA-1 values are pinned in \`audit_ovavel_manifest.py\`.

## What this can and cannot measure

Use it for three separately reported tasks:

1. **Joint foreground presence:** predict whether a clip has at least one positively labelled audio-visual segment.
2. **Temporal localization:** predict a score for each of the ten one-second segments; report segment F1 / precision / recall, and event-level F1 under the benchmark's documented matching rule.
3. **Open-vocabulary class retrieval:** rank the 67 benchmark class descriptions. Report close/seen and open/unseen separately, and also report top-1 class accuracy conditioned on a positive foreground mask.

Keep the stages decomposed. Report candidate-set definition, target rank, target-vs-best-non-target score margin, and abstention/coverage. Do not turn the margin into a probability without calibration. A target class is supplied per video; the annotations are not exhaustive multi-label labels, so other candidate classes are not proven absent from the scene. An all-zero mask means no segment is annotated as **joint audio-visual foreground**. It does not imply an empty scene or the absence of audio-only or visual-only activity.

This dataset does **not** measure SMGF's central evidence-dependence or causality claims: it has no acquisition-root lineage, independent sensor-root identity, clock uncertainty, calibration state, or causal intervention ground truth. Do not count the audio and visual streams as independent corroboration just because they are separate modalities; the benchmark does not provide acquisition lineage needed to determine dependence. Treat this as an event-detection/localization and candidate-selection external suite, not a causal-fusion validation.

## Manifest-only audit

The auditor consumes only the two small upstream metadata files; it never ingests \`.wav\`, \`.png\`, or raw video data.

    python3 research/smgf-ovavel-bridge/audit_ovavel_manifest.py \
      --metadata /data/OV-AVEL/meta_anno_files/ovave_dataset_meta.csv \
      --annotations /data/OV-AVEL/meta_anno_files/released_ovavel_dataset_anno.json \
      --out /tmp/ovavel-manifest-audit.json

The default run requires exact reviewed Git blob SHA-1 pins. Use \`--allow-unpinned-snapshot\` only after deliberately reviewing a different upstream revision; the report always records the actual Git blob identifiers. A changed snapshot must not silently inherit the earlier integrity receipt.

Run tests:

    python3 -m unittest discover -s research/smgf-ovavel-bridge -p 'test_*.py' -v

## Proposed evaluation protocol

- Freeze the upstream source revision, exact manifest blobs, class text prompts, and media availability/licence receipt.
- Use only \`train\` for supervised fitting. Use \`val\` for model selection and threshold/calibration selection. Keep \`test\` sealed until settings are frozen.
- Report test metrics split by \`close\` and \`open\`; open classes are zero-shot with respect to the training class set.
- Report clip-level event-presence precision/recall/F1, segment-level localization metrics, and open-vocabulary class accuracy as independent panels. Also report joint success: correct presence, temporal localization, and target class together.
- Include target-rival margin and class-rank distributions as diagnostics, not as evidence that every rival is absent.
- Include candidate-pool sensitivity only with fully enumerated candidate sets and stable target labels; do not silently change the vocabulary between runs.
- Keep abstention as a measured outcome. Publish risk-versus-coverage and false-foreground rates rather than hiding abstentions in accuracy.
- For SMGF-specific evidence-dependence claims, add a separate benchmark with acquisition lineage, shared and partially shared roots, clock/calibration perturbations, and independent ground truth. OV-AVEBench cannot replace it.

## Validation receipt

The manifest audit was run against the upstream metadata and annotation files on 2026-12-18. Results: 24,800 rows and annotation keys; 0 missing/extra IDs; 0 category mismatches; 0 invalid masks; 6,019 all-zero ten-segment masks; 153,403 positive segments. Source blobs: metadata \`2c95b9487190043a221a22b40da05619cda26a7c\`; annotation JSON \`ee32fec3cb056444c738143da02e84f23c02ecee\`.

This receipt verifies metadata integrity only. No media were downloaded, no model was run, and no claims are made about SMGF performance.
