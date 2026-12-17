// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later

//! # symthaea-markov
//!
//! Discrete-time Markov chains and stochastic-process analysis.
//!
//! Pure std, zero dependencies, no symthaea-core link. Checked against
//! closed-form results (two-state stationary distribution, gambler's-ruin
//! absorption).
//!
//! ## Contents
//! - chain::MarkovChain: validated transition matrix, n-step and stationary distributions
//! - absorbing: absorbing-chain analysis and absorption probabilities
//! - observer: finite-horizon first-return profiles with unresolved mass kept separate
//!
//! ## Example
//!
//!     use symthaea_markov::{MarkovChain, first_return_profile};
//!     let chain = MarkovChain::new(vec![
//!         vec![0.25, 0.25, 0.50],
//!         vec![0.10, 0.40, 0.50],
//!         vec![0.20, 0.30, 0.50],
//!     ]).unwrap();
//!     let profile = first_return_profile(&chain, &[0, 1], 3).unwrap();
//!     assert!((profile.unresolved_after_horizon()[0] - 0.125).abs() < 1e-12);

pub mod absorbing;
pub mod chain;
pub mod observer;

pub use absorbing::{Absorbing, absorption_probabilities, classify, expected_steps_to_absorption};
pub use chain::MarkovChain;
pub use observer::{FirstReturnProfile, TraceError, first_return_profile};
