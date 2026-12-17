# Binius-HDC public artifact reproducibility matrix

## Scope

This note separates the algebraic claim, measured public implementation, internal
claims and analytic comparison model. It is intended to prevent a benchmark
estimate from being presented as a measured Winterfell result.

## What this public checkout can run

| Component | Public source | Evidence status |
|---|---|---|
| 16,384-bit Binius XOR proof | `crates/hdc-zkp-bench/` | Real prover and verifier run; measured |
| Binius bundling, Hamming, CfC and FL examples | `crates/hdc-zkp-bench/src/` | Executable public benchmark workload; inspect each relation's stated scope |
| Winterfell XOR comparison in the same benchmark | `bench_winterfell_hdc_xor` | Analytic estimate only; no Winterfell dependency or AIR in this crate |
| Full Winterfell XOR circuit | `crates/mycelix-zkp-core/` | Not present in this public standalone checkout |
| Health range-proof / health attestation pipeline | `mycelix-health/crates/health-zkp/` | Not present in this public standalone checkout |
| Standalone Mycelix ZKP stub | `stubs/mycelix-zkp-core/` | Reduced subset; explicitly omits RISC0/Winterfell/Miden proof backends |

## Important claim reconciliation

The paper draft and README previously mixed several different evidence types:

- A measured 16,384-bit Binius proof.
- A public analytic Winterfell model (no Winterfell prover run).
- A separately measured 32-bit HealthRangeAir range-proof microbenchmark.
- Historical same-scale Winterfell XOR figures said to come from the full workspace.

These are not interchangeable. A measured health range proof is not a measurement of a 16K-bit XOR circuit. The public Binius benchmark's JSON explicitly says `winterfell.real_proof: false`. Therefore this public artifact does not support a same-scale empirical Winterfell speedup claim.

The algebraic observation remains valid: binary-field addition implements XOR, so the XOR relation itself is linear. The measured public Binius circuit reports 256 structural AND constraints due to equality bookkeeping. The public prime-field numbers are a model, not an actual prover result.

Any future same-scale Winterfell comparison must ship:
1. The exact Winterfell AIR source and commit.
2. Public and private input definitions and witness-generation code.
3. Exact constraint/trace accounting.
4. Raw prover and verifier output, including proof bytes/digests.
5. Hardware, OS, Rust toolchain, flags and dependency lockfile.
6. Repeated trials with median, p95, variance and independent verification.
7. A negative control proving invalid XOR output fails verification.

## Commands

Public reproducible subset:

```bash
bash papers/theory-foundations/binius-hdc/reproduce.sh --public
```

Full-paper artifact preflight (intentionally exits 2 when the separate full
workspace paths are absent):

```bash
bash papers/theory-foundations/binius-hdc/reproduce.sh --full
```

## Next benchmark gate

Do not publish a cross-backend speedup until both backends prove the exact same
16,384-bit relation with equivalent public/private inputs and equivalent
security/privacy guarantees. Record proof generation, verification, proof size,
peak RSS, CPU utilization, and energy separately. Treat analytic estimates as
models only.
