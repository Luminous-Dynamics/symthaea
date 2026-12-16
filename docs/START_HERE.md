# Start Here: Symthaea Developer Quick Start

**Time to first build:** ~5 minutes
**Time to understand:** ~15 minutes

---

## What is Symthaea?

Symthaea (Holographic Liquid Brain) is a **consciousness-first AI framework** combining:

- **HDC** - Hyperdimensional Computing (16,384D vectors)
- **LTC** - Liquid Time-Constant Networks (temporal dynamics)
- **IIT** - Integrated Information Theory (consciousness measurement)

**Version:** 2.0.0 | **Language:** Rust 2024 edition | **Pinned toolchain:** Rust 1.96.0

---

## Quick Setup

### 1. Enter Development Environment

```bash
cd /srv/luminous-dynamics/symthaea
nix develop  # Recommended: loads all dependencies
```

Or without Nix:
```bash
# The repository pins Rust 1.96.0 in rust-toolchain.toml
rustc --version
cargo --version
```

### 2. Build and Test

```bash
# Quick build (library only)
cargo build

# Run library tests across the workspace
cargo nextest run --workspace --lib

# Build with TUI shell
cargo build --features shell
```

### 3. Try It

```bash
# Run the shell (requires shell feature)
cargo run --bin symthaea-shell --features shell

# Run a demo
cargo run --example full_pipeline
```

---

## Project Structure

```
symthaea/
├── Cargo.toml
├── rust-toolchain.toml     # Pinned Rust toolchain
├── src/                    # Root cognitive runtime and application integration
├── crates/
│   ├── core/               # Core state, HDC, runtime and shared infrastructure
│   ├── domains/            # Domain-specific research and capability crates
│   └── bridges/            # Simulator, service and platform integrations
├── xtask/                  # Workspace checks and developer tooling
├── examples/               # Declared examples and research demonstrations
├── tests/                  # Root-package tests (workspace crates also own local tests)
├── docs/                   # Documentation (you are here)
└── papers/                 # Research manuscripts
```

---

## Key Documentation

| Need | Document |
|------|----------|
| **Architecture overview** | [architecture/ARCHITECTURE_DEEP_DIVE.md](architecture/) |
| **What actually works** | [HONEST_STATUS.md](HONEST_STATUS.md) |
| **Feature flags** | [FEATURE_FLAGS.md](FEATURE_FLAGS.md) |
| **Metric definitions** | [METRIC_DEFINITIONS.md](METRIC_DEFINITIONS.md) |
| **Module breakdown** | [MODULE_MAP.md](MODULE_MAP.md) |
| **Research papers** | [../papers/](../papers/) |

---

## Common Tasks

### Run a specific example

```bash
# List available examples
ls examples/*.rs | head -20

# Run one (check required features first)
cargo run --example full_pipeline
cargo run --example phi_crossvalidation --features consciousness_module
```

### Run benchmarks

```bash
# Quick benchmarks
cargo bench --bench quick

# Full consciousness benchmarks
cargo bench --bench consciousness
```

### Build for release

```bash
cargo build --release --features service
```

### Configure the API server

`ApiConfig` now includes request limits and backpressure controls. Defaults:
- `max_body_bytes`: 16 MiB
- `max_in_flight_requests`: 32

Example:

```rust
use symthaea::api::{serve_with_config, ApiConfig};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config = ApiConfig {
        allowed_origins: vec!["https://example.com".to_string()],
        bearer_token: Some("secret-token".to_string()),
        max_body_bytes: 8 * 1024 * 1024,
        max_in_flight_requests: 16,
    };

    serve_with_config("0.0.0.0:8080", config).await
}
```

### Audit or repair the SQLite memory store

Use the audit tool to find invalid encodings or memory_type values.

```bash
# Audit only
cargo run --bin symthaea-db-audit -- ./data/memories.db

# Quarantine invalid rows
cargo run --bin symthaea-db-audit -- ./data/memories.db --repair --repair-mode quarantine

# Normalize invalid memory_type values (quarantines invalid encodings)
cargo run --bin symthaea-db-audit -- ./data/memories.db --repair --repair-mode normalize
```

---

## Critical Concepts

### Hypervectors (HV)

HDC subsystems commonly use 16,384-dimensional vectors; other components retain their own typed representations:
- **Bind (XOR):** Combines concepts while preserving reversibility
- **Bundle (majority):** Aggregates multiple vectors
- **Similarity:** Cosine distance measures semantic closeness

### Tiered Phi

Consciousness is measured in 4 tiers:
1. **Exact** - True IIT (n <= 12 only)
2. **Heuristic** - HDC approximation
3. **Resonator** - Coupled oscillators
4. **Spectral** - lambda-2 (**NOT for consciousness claims**)

### Actor-Model Brain

12 subsystems communicate via message passing:
- Thalamus, Cerebellum, Motor Cortex, Prefrontal Cortex
- Meta-cognition, DMN, Sleep, Language Cortex, Active Inference, etc.

---

## Troubleshooting

### Build fails with missing dependencies

```bash
# Use nix develop for reproducible environment
nix develop

# Or install system deps manually (Ubuntu/Debian)
sudo apt install libssl-dev pkg-config libsqlite3-dev
```

### Tests fail

```bash
# Run with verbose output
cargo test -- --nocapture

# Run specific test
cargo test test_name
```

### Feature not found

```bash
# Check available features
grep -A 50 "^\[features\]" Cargo.toml
```

---

## Next Steps

1. **Explore the shell:** `cargo run --bin symthaea-shell --features shell`
2. **Read HONEST_STATUS.md:** Understand what works vs aspirational
3. **Run examples:** Start with `full_pipeline`, `phi_crossvalidation`
4. **Check the papers:** Research context in `papers/` directory

---

## Getting Help

- **Code questions:** Explore `examples/` directory
- **Architecture:** See `docs/architecture/`
- **Research:** See `papers/` and `docs/research/`

---

*Welcome to consciousness-first AI development!*
