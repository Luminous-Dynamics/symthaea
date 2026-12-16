# Symthaea Edge

A small native entry point for profiling the existing Spore text-cycle kernel
under constrained resource configurations. This is the first edge deployment
slice, not yet a fully refactored edge-only cognitive runtime.

## Why this package exists

The full Symthaea root package is a research and integration workspace. An
embedded target should not depend on it. This package depends directly on
`symthaea-spore` with default features disabled, and uses only the shared
workspace JSON serializer for benchmark receipts.

Spore itself is still a relatively broad kernel: its engine owns memory,
reasoning, causal, topology, social, workspace, FEP and other subsystems.
This package narrows the build entry point and configuration; it does not
pretend those subsystems have all been removed from the runtime.

## Profiles

| Profile | Suggested device class | Neurons/layer | Layers | Phi cadence | Semantic / episodic capacity |
|---|---|---:|---:|---:|---:|
| `pi4-2gb` | Pi 4, 2 GB | 8 | 1 | every 5 cycles | 64 / 16 |
| `pi4-4gb` | Pi 4, 4 GB | 12 | 1 | every 4 cycles | 128 / 32 |
| `pi5-4gb` | Pi 5, 4 GB | 16 | 2 | every 3 cycles | 256 / 64 |
| `mobile-low` | lower-memory phone | 12 | 1 | every 5 cycles | 96 / 24 |
| `mobile-balanced` | typical modern phone | 16 | 2 | every 4 cycles | 192 / 48 |

These are initial, unqualified presets. The device labels are suggestions only:
the runtime does not infer installed RAM or automatically choose a profile.

### HDC dimension constraint

All profiles deliberately retain 16,384 dimensions. Although `SporeConfig`
exposes `hdc_dim`, Spore's current text-cycle path uses the global
`HDC_DIMENSION` constant when encoding and padding inputs. Reducing only the
config field would create inconsistent dimensions. A genuinely dimension-
configurable engine requires an end-to-end refactor and matched quality tests.

## Build and measure

On a 64-bit Raspberry Pi OS / Linux device with Rust installed:

```sh
cargo build --release -p symthaea-edge
./target/release/symthaea-edge --profile pi4-4gb --cycles 100 --warmup 8
```

Use maximum-throughput mode to discover the raw latency ceiling:

```sh
./target/release/symthaea-edge --profile pi4-4gb --cycles 500 --warmup 20
```

Use paced mode to check whether the profile can sustain its configured target
cadence:

```sh
./target/release/symthaea-edge --profile pi4-4gb --cycles 300 --warmup 20 --paced
```

The binary prints a JSON receipt containing architecture, operating system,
configuration, initialization time, p50/p95/p99/max cycle latency, observed
throughput, deadline misses and Linux RSS/HWM snapshots when `/proc/self/status`
is available.

## Qualification protocol

A binary build is not device qualification. For every real device run, archive:

- Exact board / phone model, RAM, OS image, kernel and power supply.
- Rust version, target triple, release flags and binary SHA-256.
- Profile ID, run arguments and benchmark receipt.
- Cold-start and warm-start results, repeated at least five times.
- Temperature and frequency before/after a 30-minute paced soak.
- Idle baseline and loaded power draw / battery discharge where measurable.
- Memory growth and process restarts under memory pressure.

Do not compare results from different devices without preserving those
metadata. Do not treat a fast text-cycle benchmark as ASR/TTS qualification.

Inspect the exact dependency/feature graph used by this package with:

\`\`\`sh
cargo tree --edges features -p symthaea-edge
\`\`\`

The benchmark's \`--paced\` option is only a test scheduler. Embedding
applications must implement their own lifecycle-aware scheduler that accounts
for display state, battery, thermal pressure, audio deadlines and user activity.
The profile's \`target_hz\` is not, by itself, a guarantee that every call to
\`SporeEngine::cycle\` is throttled.

## Current limitations and next work

- This package measures Spore's text-cycle path only. It does not yet run
  microphone capture, ASR, translation or TTS.
- It does not remove all non-essential Spore subsystems from memory.
- The presets are not empirically tuned; use the receipt data to tune them.
- The mobile profiles are configuration presets. Android/iOS packaging,
  sensor adapters and audio I/O remain integration work.
- Do not lower HDC dimension until the engine is dimension-generic and the
  semantic quality regression gate passes.

Next phases should extract a minimal Spore core behind feature gates, split
STT training from inference, and integrate a selectable offline ASR/TTS
provider through `symthaea-communication`.
