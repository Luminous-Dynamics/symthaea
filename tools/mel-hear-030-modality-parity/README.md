# MEL-HEAR-030 modality-parity sidecar

This standalone Rust crate reuses the exact MEL-HEAR-009 validator through a local path dependency. It validates a sidecar containing three additional conditions; it does not duplicate the five-arm base evaluator.

## Arms

- `music_text_only`: target-item symbolic text, no audio.
- `yoked_music_text_only`: wrong-item text with matched provenance, format and token-length band, no audio.
- `audio_plus_music_text`: exact target audio plus the same target transcript used by `music_text_only`.

The report references #14147's original `raw_audio`, `no_evidence_control` and `oracle_symbolic` results to compute paired diagnostic contrasts. Each emitted modality arm preserves its model/runtime/prompt/adapter/decoding, budget, question, execution, input-context, transcript/source-work, rights-purpose, visibility-audit and audio-manifest digests. It never treats text-only accuracy as evidence of audio perception.

## Reproducible run

```sh
cargo +1.96.0 fmt --manifest-path tools/mel-hear-030-modality-parity/Cargo.toml --check
cargo +1.96.0 test --locked --manifest-path tools/mel-hear-030-modality-parity/Cargo.toml
cargo +1.96.0 clippy --locked --manifest-path tools/mel-hear-030-modality-parity/Cargo.toml --all-targets -- -D warnings
cargo +1.96.0 run --locked --manifest-path tools/mel-hear-030-modality-parity/Cargo.toml -- benchmarks/mel/registry/mel-hear-030-modality-parity-synthetic-v0.json
```

## Claim boundary

The retained fixture is synthetic known-answer data. It tests modality linkage, matched conditions, wrong-item yoking, token-length tolerance, audio leakage and reference-label isolation. It makes no PianoBench reproduction, external model comparison, natural-performance claim, human-validity claim or SOTA claim. The sidecar validates digest shape, matched declared identities, and caller-declared permission/visibility flags. It does not authenticate legal rights, prove transcript contents match their digests, verify external visibility-audit contents, establish that provider execution consumed the declared input, or prove absence of leakage from hidden provider context.
