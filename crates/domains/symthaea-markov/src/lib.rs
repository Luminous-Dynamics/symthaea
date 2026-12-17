// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later

//! # symthaea-markov
//!
//! Discrete-time Markov chains and stochastic-process analysis — foundational
//! machinery the workspace lacked, though queueing (\`operations-research\`),
//! disease dynamics (\`epidemiology\`), decision processes, and ranking all rest
//! on it.
//!
//! Pure \`std\`, zero dependencies, no \`symthaea-core\` link. Checked against
//! closed-form results (two-state stationary distribution, gambler's-ruin
//! absorption).
//!
//! ## Contents
//! - [\`chain::MarkovChain\`] — validated transition matrix, n-step and
//!   stationary distributions
//! - [\`absorbing\`] — absorbing-chain analysis: expected steps to absorption and
//!   absorption probabilities, via the fundamental matrix N = (I − Q)⁻¹
//! - [\`observer\`] — finite-horizon first-return profiles with unresolved mass
//!   kept separate; unresolved mass is not silently classified as escape.
//!
//! ## Examples
//!
//! Two-state chain: stationary distribution is (5/6, 1/6).
//!
//! \`\`\`
//! use symthaea_markov::chain::MarkovChain;
//! let c = MarkovChain::new(vec![vec![0.9, 0.1], vec![0.5, 0.5]]).unwrap();
//! let pi = c.stationary_distribution(1000);
//! assert!((pi[0] - 5.0 / 6.0).abs() < 1e-9);
//! \`\`\`
//!
//! Finite-horizon observer trace:
//!
//! \`\`\`
//! use symthaea_markov::{MarkovChain, first_return_profile};
//! let chain = MarkovChain::new(vec![
//!     vec![0.25, 0.25, 0.50],
//!     vec![0.10, 0.40, 0.50],
//!     vec![0.20, 0.30, 0.50],
//! ]).unwrap();
//! let profile = first_return_profile(&chain, &[0, 1], 3).unwrap();
//! assert!((profile.unresolved_after_horizon()[0] - 0.125).abs() < 1e-12);
//! \`\`\`

pub mod absorbing;
pub mod chain;
pub mod observer;

pub use absorbing::{Absorbing, absorption_probabilities, classify, expected_steps_to_absorption};
pub use chain::MarkovChain;
pub use observer::{FirstReturnProfile, TraceError, first_return_profile};
