// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root
//! Runs the Spore text-cycle path under a named edge resource profile and
//! emits a JSON benchmark receipt. Build time and on-device performance are
//! intentionally measured separately.

use std::error::Error;
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use symthaea_edge::EdgeProfile;
use symthaea_spore::engine::SporeEngine;

#[derive(Debug)]
struct Args {
    profile: EdgeProfile,
    cycles: usize,
    warmup_cycles: usize,
    input: String,
    paced: bool,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            profile: EdgeProfile::Pi4FourGb,
            cycles: 100,
            warmup_cycles: 8,
            input: "A person asks what the system observed and what remains uncertain.".into(),
            paced: false,
        }
    }
}

fn parse_args() -> Result<Option<Args>, String> {
    let mut parsed = Args::default();
    let mut args = std::env::args().skip(1);

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--profile" => {
                let value = args.next().ok_or("--profile requires a value")?;
                parsed.profile = value.parse()?;
            }
            "--cycles" => {
                let value = args.next().ok_or("--cycles requires a value")?;
                parsed.cycles = value
                    .parse()
                    .map_err(|_| format!("invalid cycle count '{value}'"))?;
                if parsed.cycles == 0 {
                    return Err("--cycles must be greater than zero".into());
                }
            }
            "--warmup" => {
                let value = args.next().ok_or("--warmup requires a value")?;
                parsed.warmup_cycles = value
                    .parse()
                    .map_err(|_| format!("invalid warmup count '{value}'"))?;
            }
            "--input" => {
                parsed.input = args.next().ok_or("--input requires a value")?;
            }
            "--paced" => parsed.paced = true,
            "--help" | "-h" => {
                print_help();
                return Ok(None);
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
    }

    Ok(Some(parsed))
}

fn print_help() {
    println!(
        "Symthaea Edge benchmark\n\
         Usage: symthaea-edge [OPTIONS]\n\n\
         Options:\n\
         --profile NAME   pi4-2gb | pi4-4gb | pi5-4gb | mobile-low | mobile-balanced\n\
         --cycles N      Measured cycles (default: 100)\n\
         --warmup N      Unmeasured warmup cycles (default: 8)\n\
         --input TEXT    Fixed input used for each measured cycle\n\
         --paced         Sleep to the profile target_hz; otherwise measure maximum throughput\n"
    );
}

fn linux_memory_kib(field: &str) -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    status.lines().find_map(|line| {
        let (name, rest) = line.split_once(':')?;
        if name != field {
            return None;
        }
        rest.split_whitespace().next()?.parse().ok()
    })
}

fn percentile(sorted: &[u64], percentile: usize) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let index = (sorted.len() * percentile).div_ceil(100).saturating_sub(1);
    sorted[index.min(sorted.len() - 1)]
}

fn median(sorted: &[u64]) -> u64 {
    match sorted.len() {
        0 => 0,
        n if n % 2 == 1 => sorted[n / 2],
        n => (sorted[n / 2 - 1] + sorted[n / 2]) / 2,
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let Some(args) = parse_args().map_err(|e| format!("{e}\nUse --help for usage."))? else {
        return Ok(());
    };

    let config = args.profile.spore_config();
    let init_start = Instant::now();
    let mut engine = SporeEngine::new(config.clone());
    let init_ms = init_start.elapsed().as_secs_f64() * 1_000.0;
    let rss_after_init_kib = linux_memory_kib("VmRSS");
    let hwm_after_init_kib = linux_memory_kib("VmHWM");

    for _ in 0..args.warmup_cycles {
        let _ = engine.cycle(&args.input);
    }

    let period = Duration::from_secs_f64(1.0 / f64::from(config.target_hz));
    let mut latencies_us = Vec::with_capacity(args.cycles);
    let mut deadline_misses = 0usize;
    let benchmark_start = Instant::now();
    let mut last_result = None;

    for _ in 0..args.cycles {
        let cycle_start = Instant::now();
        last_result = Some(engine.cycle(&args.input));
        let elapsed = cycle_start.elapsed();
        latencies_us.push(elapsed.as_micros().min(u64::MAX as u128) as u64);

        if args.paced {
            let deadline = cycle_start + period;
            let now = Instant::now();
            if now < deadline {
                std::thread::sleep(deadline - now);
            } else {
                deadline_misses += 1;
            }
        }
    }

    let total_seconds = benchmark_start.elapsed().as_secs_f64();
    latencies_us.sort_unstable();
    let rss_after_benchmark_kib = linux_memory_kib("VmRSS");
    let hwm_after_benchmark_kib = linux_memory_kib("VmHWM");
    let last_result = last_result.ok_or("benchmark completed without a cycle result")?;

    let spec = json!({
        "profile": args.profile.id(),
        "architecture": std::env::consts::ARCH,
        "operating_system": std::env::consts::OS,
        "spore": {
            "hdc_dimension": config.hdc_dim,
            "neurons_per_layer": config.neurons_per_layer,
            "network_layers": config.network_layers,
            "phi_every_n_cycles": config.phi_every_n_cycles,
            "target_hz": config.target_hz,
            "semantic_memory_capacity": config.semantic_memory_capacity,
            "episodic_memory_capacity": config.episodic_memory_capacity,
        },
        "run": {
            "cycles": args.cycles,
            "warmup_cycles": args.warmup_cycles,
            "paced": args.paced,
            "initialization_ms": init_ms,
            "elapsed_seconds": total_seconds,
            "observed_cycles_per_second": args.cycles as f64 / total_seconds.max(f64::EPSILON),
            "deadline_misses": deadline_misses,
            "latency_us": {
                "median": median(&latencies_us),
                "p95": percentile(&latencies_us, 95),
                "p99": percentile(&latencies_us, 99),
                "max": latencies_us.last().copied().unwrap_or(0),
            },
            "memory_kib": {
                "rss_after_init": rss_after_init_kib,
                "rss_after_benchmark": rss_after_benchmark_kib,
                "peak_rss_after_init": hwm_after_init_kib,
                "peak_rss_after_benchmark": hwm_after_benchmark_kib,
                "available": rss_after_init_kib.is_some() || rss_after_benchmark_kib.is_some(),
            }
        },
        "last_cycle": {
            "cycle": last_result.cycle,
            "consciousness_level_simulated": last_result.consciousness_level,
            "prediction_error": last_result.prediction_error,
            "harmony_alignment": last_result.harmony_alignment,
            "epistemic_evidence_level": last_result.epistemic_status.evidence_level,
            "epistemic_confidence": last_result.epistemic_status.honest_confidence,
        },
        "qualification": {
            "status": "measurement_only",
            "note": "This receipt measures the Spore text-cycle path. It does not qualify ASR, TTS, translation, multilingual quality, battery life, thermal stability, or sustained real-time operation."
        }
    });

    println!("{}", serde_json::to_string_pretty(&spec)?);
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("symthaea-edge: {error}");
        std::process::exit(2);
    }
}
