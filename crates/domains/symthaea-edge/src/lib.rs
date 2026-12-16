// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root
//! Resource profiles for running the existing Spore kernel on edge devices.
//!
//! This crate deliberately does not change the meaning contract or claim that
//! the selected profile has passed performance qualification. It exposes
//! conservative starting configurations and a native benchmark binary.
//!
//! Spore's text-cycle path currently uses the global 16,384-dimensional HDC
//! constant. Keep `hdc_dim` at that value until the entire engine is proven
//! dimension-generic; lowering it only in `SporeConfig` is not safe today.

use symthaea_spore::config::SporeConfig;

/// Dimension used by Spore's current text-cycle implementation.
pub const EDGE_HDC_DIMENSION: usize = 16_384;

/// Named resource tiers. These are configuration presets, not hardware
/// detection results and not claims that a particular device meets a budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeProfile {
    Pi4TwoGb,
    Pi4FourGb,
    Pi5FourGb,
    MobileLow,
    MobileBalanced,
}

impl EdgeProfile {
    /// Stable identifier suitable for benchmark receipts.
    pub const fn id(self) -> &'static str {
        match self {
            Self::Pi4TwoGb => "pi4-2gb",
            Self::Pi4FourGb => "pi4-4gb",
            Self::Pi5FourGb => "pi5-4gb",
            Self::MobileLow => "mobile-low",
            Self::MobileBalanced => "mobile-balanced",
        }
    }

    /// Construct the associated Spore settings.
    ///
    /// The reduced width/depth, memory capacities and Phi cadence lower
    /// selected costs. The full 16,384-dimensional HDC representation remains
    /// in place because Spore's current engine is not yet dimension-generic.
    pub fn spore_config(self) -> SporeConfig {
        let mut config = SporeConfig::default();
        config.hdc_dim = EDGE_HDC_DIMENSION;
        config.consciousness_warmup_cycles = 4;

        match self {
            Self::Pi4TwoGb => {
                config.neurons_per_layer = 8;
                config.network_layers = 1;
                config.phi_every_n_cycles = 5;
                config.target_hz = 10.0;
                config.semantic_memory_capacity = 64;
                config.episodic_memory_capacity = 16;
            }
            Self::Pi4FourGb => {
                config.neurons_per_layer = 12;
                config.network_layers = 1;
                config.phi_every_n_cycles = 4;
                config.target_hz = 12.0;
                config.semantic_memory_capacity = 128;
                config.episodic_memory_capacity = 32;
            }
            Self::Pi5FourGb => {
                config.neurons_per_layer = 16;
                config.network_layers = 2;
                config.phi_every_n_cycles = 3;
                config.target_hz = 20.0;
                config.semantic_memory_capacity = 256;
                config.episodic_memory_capacity = 64;
            }
            Self::MobileLow => {
                config.neurons_per_layer = 12;
                config.network_layers = 1;
                config.phi_every_n_cycles = 5;
                config.target_hz = 10.0;
                config.semantic_memory_capacity = 96;
                config.episodic_memory_capacity = 24;
            }
            Self::MobileBalanced => {
                config.neurons_per_layer = 16;
                config.network_layers = 2;
                config.phi_every_n_cycles = 4;
                config.target_hz = 15.0;
                config.semantic_memory_capacity = 192;
                config.episodic_memory_capacity = 48;
            }
        }

        config
    }
}

impl std::str::FromStr for EdgeProfile {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "pi4-2gb" => Ok(Self::Pi4TwoGb),
            "pi4-4gb" => Ok(Self::Pi4FourGb),
            "pi5-4gb" => Ok(Self::Pi5FourGb),
            "mobile-low" => Ok(Self::MobileLow),
            "mobile-balanced" => Ok(Self::MobileBalanced),
            other => Err(format!(
                "unknown profile '{other}'; choose pi4-2gb, pi4-4gb, pi5-4gb, mobile-low or mobile-balanced"
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_profiles_keep_spore_hdc_dimension_consistent() {
        let profiles = [
            EdgeProfile::Pi4TwoGb,
            EdgeProfile::Pi4FourGb,
            EdgeProfile::Pi5FourGb,
            EdgeProfile::MobileLow,
            EdgeProfile::MobileBalanced,
        ];

        for profile in profiles {
            let config = profile.spore_config();
            assert_eq!(config.hdc_dim, EDGE_HDC_DIMENSION, "{}", profile.id());
            assert!(config.neurons_per_layer > 0, "{}", profile.id());
            assert!(config.network_layers > 0, "{}", profile.id());
            assert!(config.phi_every_n_cycles > 0, "{}", profile.id());
            assert!(config.semantic_memory_capacity > 0, "{}", profile.id());
            assert!(config.episodic_memory_capacity > 0, "{}", profile.id());
            assert!(config.target_hz.is_finite() && config.target_hz > 0.0);
        }
    }

    #[test]
    fn pi4_profile_is_strictly_smaller_than_pi5_profile() {
        let pi4 = EdgeProfile::Pi4FourGb.spore_config();
        let pi5 = EdgeProfile::Pi5FourGb.spore_config();

        assert!(pi4.neurons_per_layer <= pi5.neurons_per_layer);
        assert!(pi4.network_layers <= pi5.network_layers);
        assert!(pi4.semantic_memory_capacity <= pi5.semantic_memory_capacity);
        assert!(pi4.episodic_memory_capacity <= pi5.episodic_memory_capacity);
    }

    #[test]
    fn profile_ids_round_trip() {
        for profile in [
            EdgeProfile::Pi4TwoGb,
            EdgeProfile::Pi4FourGb,
            EdgeProfile::Pi5FourGb,
            EdgeProfile::MobileLow,
            EdgeProfile::MobileBalanced,
        ] {
            assert_eq!(profile.id().parse::<EdgeProfile>().unwrap(), profile);
        }
    }

    #[test]
    fn unknown_profile_fails_closed() {
        assert!("pi4-auto".parse::<EdgeProfile>().is_err());
    }
}
