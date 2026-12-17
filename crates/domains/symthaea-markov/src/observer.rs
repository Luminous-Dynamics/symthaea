// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Finite-horizon first-return profiles for observer windows.
//!
//! Returned mass and mass still outside the observer at the horizon are kept
//! separate. Unresolved mass may return later; it is not an escape estimate.

use crate::chain::MarkovChain;
use std::fmt;

/// Errors while constructing a finite-horizon observer trace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TraceError {
    EmptyObserverWindow,
    ZeroHorizon,
    DuplicateObserverState(usize),
    ObserverStateOutOfBounds { state: usize, state_count: usize },
}

impl fmt::Display for TraceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyObserverWindow => write!(f, "observer window is empty"),
            Self::ZeroHorizon => write!(f, "trace horizon must be at least one step"),
            Self::DuplicateObserverState(state) => {
                write!(f, "observer window contains duplicate state {state}")
            }
            Self::ObserverStateOutOfBounds { state, state_count } => write!(
                f,
                "observer state {state} is outside a chain with {state_count} states"
            ),
        }
    }
}

impl std::error::Error for TraceError {}

/// Exact-step first-return probabilities and unresolved mass.
///
/// return_by_step[t][i][j] is the probability that a trajectory starting in
/// observer_states[i] first returns at exactly step t + 1, at observer state j.
/// unresolved_mass_by_step[t][i] is the probability that it remains outside
/// the observer after t + 1 steps. It includes late-return and non-returning
/// paths; this type does not conflate or classify those cases.
///
/// Observer-state ordering is preserved exactly as supplied by the caller.
#[derive(Debug, Clone, PartialEq)]
pub struct FirstReturnProfile {
    pub observer_states: Vec<usize>,
    pub return_by_step: Vec<Vec<Vec<f64>>>,
    pub unresolved_mass_by_step: Vec<Vec<f64>>,
    pub max_mass_residual: f64,
}

impl FirstReturnProfile {
    pub fn horizon(&self) -> usize {
        self.return_by_step.len()
    }

    pub fn unresolved_after_horizon(&self) -> &[f64] {
        self.unresolved_mass_by_step
            .last()
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub fn cumulative_return_matrix(&self) -> Vec<Vec<f64>> {
        let n = self.observer_states.len();
        let mut cumulative = vec![vec![0.0; n]; n];
        for matrix in &self.return_by_step {
            for i in 0..n {
                for j in 0..n {
                    cumulative[i][j] += matrix[i][j];
                }
            }
        }
        cumulative
    }
}

/// Compute first-return destination probabilities at every exact step up to
/// horizon. No returned mass is propagated again, and no mass is renormalized.
///
/// For observer A and hidden complement H:
/// R1 = P_AA, M1 = P_AH;
/// Rt = M(t-1) P_HA, Mt = M(t-1) P_HH for t >= 2.
///
/// The cumulative first-return mass plus unresolved mass is one at every
/// represented prefix, up to floating-point and input row-sum tolerance.
pub fn first_return_profile(
    chain: &MarkovChain,
    observer_states: &[usize],
    horizon: usize,
) -> Result<FirstReturnProfile, TraceError> {
    if observer_states.is_empty() {
        return Err(TraceError::EmptyObserverWindow);
    }
    if horizon == 0 {
        return Err(TraceError::ZeroHorizon);
    }

    let state_count = chain.size();
    let mut is_observer = vec![false; state_count];
    for &state in observer_states {
        if state >= state_count {
            return Err(TraceError::ObserverStateOutOfBounds {
                state,
                state_count,
            });
        }
        if is_observer[state] {
            return Err(TraceError::DuplicateObserverState(state));
        }
        is_observer[state] = true;
    }

    let hidden_states: Vec<usize> = (0..state_count)
        .filter(|&state| !is_observer[state])
        .collect();
    let visible_count = observer_states.len();
    let hidden_count = hidden_states.len();
    let p = chain.transition();

    let mut first_return = vec![vec![0.0; visible_count]; visible_count];
    let mut hidden_mass = vec![vec![0.0; hidden_count]; visible_count];
    for (start_index, &start_state) in observer_states.iter().enumerate() {
        for (destination_index, &destination_state) in observer_states.iter().enumerate() {
            first_return[start_index][destination_index] = p[start_state][destination_state];
        }
        for (hidden_index, &hidden_state) in hidden_states.iter().enumerate() {
            hidden_mass[start_index][hidden_index] = p[start_state][hidden_state];
        }
    }

    let mut return_by_step = Vec::with_capacity(horizon);
    let mut unresolved_mass_by_step = Vec::with_capacity(horizon);
    let mut cumulative_return = vec![0.0; visible_count];
    let mut max_mass_residual: f64 = 0.0;

    for step_index in 0..horizon {
        if step_index > 0 {
            let mut returns_now = vec![vec![0.0; visible_count]; visible_count];
            let mut remains_hidden = vec![vec![0.0; hidden_count]; visible_count];

            for start_index in 0..visible_count {
                for (hidden_index, &hidden_state) in hidden_states.iter().enumerate() {
                    let mass = hidden_mass[start_index][hidden_index];
                    if mass == 0.0 {
                        continue;
                    }
                    for (destination_index, &destination_state) in
                        observer_states.iter().enumerate()
                    {
                        returns_now[start_index][destination_index] +=
                            mass * p[hidden_state][destination_state];
                    }
                    for (next_hidden_index, &next_hidden_state) in
                        hidden_states.iter().enumerate()
                    {
                        remains_hidden[start_index][next_hidden_index] +=
                            mass * p[hidden_state][next_hidden_state];
                    }
                }
            }
            first_return = returns_now;
            hidden_mass = remains_hidden;
        }

        for start_index in 0..visible_count {
            cumulative_return[start_index] += first_return[start_index].iter().sum::<f64>();
        }
        let unresolved: Vec<f64> = hidden_mass
            .iter()
            .map(|row| row.iter().sum::<f64>())
            .collect();
        for start_index in 0..visible_count {
            let residual = (1.0 - cumulative_return[start_index] - unresolved[start_index]).abs();
            max_mass_residual = max_mass_residual.max(residual);
        }

        return_by_step.push(first_return.clone());
        unresolved_mass_by_step.push(unresolved);
    }

    Ok(FirstReturnProfile {
        observer_states: observer_states.to_vec(),
        return_by_step,
        unresolved_mass_by_step,
        max_mass_residual,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn three_state_chain() -> MarkovChain {
        MarkovChain::new(vec![
            vec![0.25, 0.25, 0.50],
            vec![0.10, 0.40, 0.50],
            vec![0.20, 0.30, 0.50],
        ])
        .unwrap()
    }

    #[test]
    fn reports_first_return_destination_by_exact_step() {
        let profile = first_return_profile(&three_state_chain(), &[0, 1], 3).unwrap();
        assert_eq!(profile.observer_states, vec![0, 1]);
        assert!((profile.return_by_step[0][0][0] - 0.25).abs() < 1e-12);
        assert!((profile.return_by_step[1][0][0] - 0.10).abs() < 1e-12);
        assert!((profile.return_by_step[1][0][1] - 0.15).abs() < 1e-12);
        assert!((profile.return_by_step[2][1][0] - 0.05).abs() < 1e-12);
        assert!((profile.return_by_step[2][1][1] - 0.075).abs() < 1e-12);
        assert!((profile.unresolved_mass_by_step[0][0] - 0.50).abs() < 1e-12);
        assert!((profile.unresolved_mass_by_step[1][0] - 0.25).abs() < 1e-12);
        assert!((profile.unresolved_after_horizon()[0] - 0.125).abs() < 1e-12);
        assert!(profile.max_mass_residual < 1e-12);
    }

    #[test]
    fn unresolved_mass_includes_a_closed_hidden_class_without_renormalization() {
        let chain = MarkovChain::new(vec![
            vec![0.5, 0.0, 0.5],
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0],
        ]).unwrap();
        let profile = first_return_profile(&chain, &[0, 1], 5).unwrap();
        for step in 0..5 {
            assert!((profile.unresolved_mass_by_step[step][0] - 0.5).abs() < 1e-12);
        }
        assert!((profile.cumulative_return_matrix()[0][0] - 0.5).abs() < 1e-12);
        assert!(profile.max_mass_residual < 1e-12);
    }

    #[test]
    fn caller_observer_order_is_preserved() {
        let profile = first_return_profile(&three_state_chain(), &[1, 0], 1).unwrap();
        assert_eq!(profile.observer_states, vec![1, 0]);
        assert!((profile.return_by_step[0][0][0] - 0.40).abs() < 1e-12);
        assert!((profile.return_by_step[0][0][1] - 0.10).abs() < 1e-12);
        assert!((profile.return_by_step[0][1][0] - 0.25).abs() < 1e-12);
    }

    #[test]
    fn full_state_space_window_has_no_unresolved_mass() {
        let profile = first_return_profile(&three_state_chain(), &[0, 1, 2], 2).unwrap();
        assert_eq!(profile.unresolved_mass_by_step[0], vec![0.0; 3]);
        assert_eq!(profile.unresolved_mass_by_step[1], vec![0.0; 3]);
        assert!(profile.max_mass_residual < 1e-12);
    }

    #[test]
    fn rejects_invalid_observer_windows_and_horizons() {
        let chain = three_state_chain();
        assert_eq!(first_return_profile(&chain, &[], 1).unwrap_err(),
                   TraceError::EmptyObserverWindow);
        assert_eq!(first_return_profile(&chain, &[0], 0).unwrap_err(),
                   TraceError::ZeroHorizon);
        assert_eq!(first_return_profile(&chain, &[0, 0], 1).unwrap_err(),
                   TraceError::DuplicateObserverState(0));
        assert_eq!(
            first_return_profile(&chain, &[3], 1).unwrap_err(),
            TraceError::ObserverStateOutOfBounds { state: 3, state_count: 3 }
        );
    }
}
