# Beverage Benchmark Harness

This nested Rust workspace compiles the focused beverage benchmark tools without changing or excluding anything from the monorepo's root workspace.

## Commands

From the repository root:

```bash
cargo fmt --all -- --check
cargo test --manifest-path tools/beverage-benchmark-harness/Cargo.toml
cargo clippy --manifest-path tools/beverage-benchmark-harness/Cargo.toml --all-targets -- -D warnings

EXPECTED_HEAD="$(git rev-parse HEAD)"
cargo run --manifest-path tools/beverage-benchmark-harness/Cargo.toml --bin beverage_benchmark_receipt -- \
  --corpus docs/research/beverage-engineering-scenarios-v1.json \
  --schema docs/research/beverage-engineering-scenarios-v1.schema.json \
  --expected-head "$EXPECTED_HEAD" \
  --out /tmp/beverage-benchmark-receipt.json

cargo run --manifest-path tools/beverage-benchmark-harness/Cargo.toml --bin schema_contract_audit -- \
  --schema docs/research/beverage-engineering-scenarios-v1.schema.json \
  --instance docs/research/beverage-engineering-scenarios-v1.json \
  --out /tmp/beverage-schema-receipt.json

cargo run --manifest-path tools/beverage-benchmark-harness/Cargo.toml --bin wine_quality_source_audit -- \
  --input /path/to/winequality-red.csv --color red \
  --out /tmp/wine-quality-intake.json

cargo run --manifest-path tools/beverage-benchmark-harness/Cargo.toml --bin fermentation_time_series_audit -- \
  --input /path/to/Onetto2026_Figure1_raw_data_final.txt --dataset figure1 \
  --out /tmp/dryad-fermentation-intake.json
```

## Executables

- `beverage_benchmark_receipt`: strict synthetic fixture semantics, negative controls, group split leakage, post-cutoff feature rejection, rights state, schema enums, source digests and exact HEAD.
- `schema_contract_audit`: local JSON Schema Draft 2020-12 validation. External file/network schema references are rejected.
- `wine_quality_source_audit`: local UCI wine CSV header/row/value intake checks and SHA-256 receipt. Source identity remains caller-declared.
- `fermentation_time_series_audit`: local Dryad TSV intake checks, reordered-column reporting, separate NA/ND counts and duplicate observation-key audit.

## Claims that remain out of scope

A passing source audit is not proof of data authenticity, independent experimental units, model quality, fermentation completion, sensory preference, food safety, shelf life, regulatory compliance or industrial transfer. The Dryad source's `rep` variable is a technical replicate and must not be treated as an independent batch. UCI Wine Quality is a static chemistry-to-recorded-score dataset without vintage, site or process-history identifiers. Public review scores, trained-panel descriptors and consumer preference are distinct targets.
