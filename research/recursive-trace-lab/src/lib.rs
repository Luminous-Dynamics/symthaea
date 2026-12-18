//! Finite-state first-return trace kernels.
//!
//! This crate implements the numerical core only. Policy hierarchies,
//! optimization objectives, and visualizations are deliberately separate so
//! that mathematical trace semantics cannot be changed by a UI or agent layer.

pub mod approximate;
pub mod artifact_export;

use std::collections::{HashSet, VecDeque};
use std::error::Error;
use std::fmt::{Display, Formatter};
use std::hash::Hash;

/// Tolerance for validating externally supplied stochastic rows.
pub const STOCHASTIC_TOLERANCE: f64 = 1.0e-10;
/// Tolerance for validating computed trace rows.
pub const TRACE_TOLERANCE: f64 = 1.0e-10;

#[derive(Debug, Clone, PartialEq)]
pub enum TraceError {
    EmptyStateSpace,
    DimensionMismatch { states: usize, rows: usize },
    NonSquareMatrix { row: usize, expected: usize, actual: usize },
    DuplicateState,
    NonFiniteProbability { row: usize, column: usize },
    ProbabilityOutOfRange { row: usize, column: usize, value: f64 },
    RowNotStochastic { row: usize, sum: f64 },
    EmptyWindow,
    EmptyHorizon,
    DuplicateWindowIndex { index: usize },
    WindowIndexOutOfBounds { index: usize, state_count: usize },
    NonTransientHiddenBlock { pivot: f64, threshold: f64 },
    InvalidComputedKernel {
        row: usize,
        sum: f64,
        minimum_entry: f64,
        maximum_entry: f64,
    },
    NumericalInstability { residual: f64, backward_error: f64 },
    InvalidFirstHitDistribution { row: usize, hit_probability: f64, minimum_entry: f64, maximum_entry: f64 },
    InvalidFirstHitTimeMass {
        row: usize,
        observed_mass: f64,
        tail_probability: f64,
        non_arrival_probability: f64,
    },
    InvalidExpectedDuration { state: usize, value: f64 },
    EmptyActionSet,
    PolicyRowDimensionMismatch { state: usize, expected: usize, actual: usize },
    EmptyPartition,
    EmptyPartitionBlock { block: usize },
    PartitionStateOutOfBounds { state: usize, state_count: usize },
    DuplicatePartitionState { state: usize },
    IncompletePartition { state: usize },
    NonLumpablePartition {
        block: usize,
        state: usize,
        representative: usize,
        destination_block: usize,
        probability: f64,
        representative_probability: f64,
    },
}

impl Display for TraceError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyStateSpace => write!(f, "state space must not be empty"),
            Self::DimensionMismatch { states, rows } => {
                write!(f, "state count ({states}) does not match matrix rows ({rows})")
            }
            Self::NonSquareMatrix { row, expected, actual } => write!(
                f,
                "transition matrix row {row} has {actual} columns; expected {expected}"
            ),
            Self::DuplicateState => write!(f, "state identifiers must be unique"),
            Self::NonFiniteProbability { row, column } => {
                write!(f, "transition [{row}, {column}] is not finite")
            }
            Self::ProbabilityOutOfRange { row, column, value } => write!(
                f,
                "transition [{row}, {column}]={value} is outside [0, 1]"
            ),
            Self::RowNotStochastic { row, sum } => {
                write!(f, "transition row {row} sums to {sum}, not 1")
            }
            Self::EmptyWindow => write!(f, "observer window must contain at least one state"),
            Self::EmptyHorizon => write!(f, "return-time horizon must be at least one transition"),
            Self::DuplicateWindowIndex { index } => {
                write!(f, "observer window contains duplicate index {index}")
            }
            Self::WindowIndexOutOfBounds { index, state_count } => write!(
                f,
                "observer index {index} is out of bounds for {state_count} states"
            ),
            Self::NonTransientHiddenBlock { pivot, threshold } => write!(
                f,
                "hidden block is non-transient or numerically singular (pivot={pivot:e}, threshold={threshold:e})"
            ),
            Self::InvalidComputedKernel {
                row,
                sum,
                minimum_entry,
                maximum_entry,
            } => write!(
                f,
                "computed trace row {row} is invalid (sum={sum:e}, min={minimum_entry:e}, max={maximum_entry:e})"
            ),
            Self::NumericalInstability { residual, backward_error } => {
                write!(f, "linear solve is numerically unstable (absolute residual={residual:e}, componentwise backward error={backward_error:e})")
            }
            Self::InvalidFirstHitDistribution { row, hit_probability, minimum_entry, maximum_entry } => write!(
                f,
                "first-hit row {row} is invalid (hit probability={hit_probability:e}, min={minimum_entry:e}, max={maximum_entry:e})"
            ),
            Self::InvalidFirstHitTimeMass {
                row,
                observed_mass,
                tail_probability,
                non_arrival_probability,
            } => write!(
                f,
                "first-hit time mass for start state {row} is invalid (observed={observed_mass:e}, tail={tail_probability:e}, non-arrival={non_arrival_probability:e})"
            ),
            Self::InvalidExpectedDuration { state, value } => write!(
                f,
                "conditional expected handoff duration for state {state} is invalid: {value:e}"
            ),
            Self::EmptyActionSet => write!(f, "a policy-induced kernel requires at least one action"),
            Self::PolicyRowDimensionMismatch { state, expected, actual } => write!(
                f,
                "policy row {state} has {actual} action probabilities; expected {expected}"
            ),
            Self::EmptyPartition => write!(f, "state partition must contain at least one block"),
            Self::EmptyPartitionBlock { block } => write!(f, "partition block {block} is empty"),
            Self::PartitionStateOutOfBounds { state, state_count } => write!(
                f,
                "partition state {state} is out of bounds for {state_count} states"
            ),
            Self::DuplicatePartitionState { state } => write!(
                f,
                "state {state} appears more than once in the partition"
            ),
            Self::IncompletePartition { state } => write!(
                f,
                "partition omits state {state}"
            ),
            Self::NonLumpablePartition {
                block,
                state,
                representative,
                destination_block,
                probability,
                representative_probability,
            } => write!(
                f,
                "partition is not strongly lumpable: states {representative} and {state} in block {block} have different transition mass to block {destination_block} ({representative_probability} vs {probability})"
            ),
        }
    }
}

impl Error for TraceError {}

/// A finite row-stochastic Markov kernel with stable, caller-defined state IDs.
#[derive(Debug, Clone, PartialEq)]
pub struct MarkovKernel<S> {
    states: Vec<S>,
    transitions: Vec<Vec<f64>>,
}

impl<S> MarkovKernel<S>
where
    S: Eq + Hash,
{
    /// Construct a validated finite Markov kernel.
    pub fn new(states: Vec<S>, transitions: Vec<Vec<f64>>) -> Result<Self, TraceError> {
        if states.is_empty() {
            return Err(TraceError::EmptyStateSpace);
        }
        if states.len() != transitions.len() {
            return Err(TraceError::DimensionMismatch {
                states: states.len(),
                rows: transitions.len(),
            });
        }

        let mut seen = HashSet::with_capacity(states.len());
        for state in &states {
            if !seen.insert(state) {
                return Err(TraceError::DuplicateState);
            }
        }

        let n = states.len();
        for (row_index, row) in transitions.iter().enumerate() {
            if row.len() != n {
                return Err(TraceError::NonSquareMatrix {
                    row: row_index,
                    expected: n,
                    actual: row.len(),
                });
            }
            let mut sum = 0.0;
            for (column_index, value) in row.iter().copied().enumerate() {
                if !value.is_finite() {
                    return Err(TraceError::NonFiniteProbability {
                        row: row_index,
                        column: column_index,
                    });
                }
                if !(0.0..=1.0).contains(&value) {
                    return Err(TraceError::ProbabilityOutOfRange {
                        row: row_index,
                        column: column_index,
                        value,
                    });
                }
                sum += value;
            }
            if (sum - 1.0).abs() > STOCHASTIC_TOLERANCE {
                return Err(TraceError::RowNotStochastic {
                    row: row_index,
                    sum,
                });
            }
        }

        Ok(Self { states, transitions })
    }

    pub fn states(&self) -> &[S] {
        &self.states
    }

    pub fn transitions(&self) -> &[Vec<f64>] {
        &self.transitions
    }

    pub fn state_count(&self) -> usize {
        self.states.len()
    }

    /// Construct the closed-loop Markov kernel induced by a stationary policy.
    ///
    /// action_transitions[a][s][s_next] is the transition probability for
    /// action a, and policy[s][a] is the probability of selecting action a
    /// in state s. The induced dynamics are:
    ///
    ///   P_pi(s, s_next) = sum_a policy(s, a) * P_a(s, s_next)
    ///
    /// This lets trace and handoff operations run on the dynamics of the
    /// controller that will actually execute the transition. History-dependent
    /// policies must first be augmented with a sufficient controller state;
    /// this constructor represents a memoryless state-conditioned policy.
    pub fn under_policy(
        states: Vec<S>,
        action_transitions: Vec<Vec<Vec<f64>>>,
        policy: Vec<Vec<f64>>,
    ) -> Result<Self, TraceError>
    where
        S: Clone,
    {
        if action_transitions.is_empty() {
            return Err(TraceError::EmptyActionSet);
        }
        if states.is_empty() {
            return Err(TraceError::EmptyStateSpace);
        }
        if policy.len() != states.len() {
            return Err(TraceError::DimensionMismatch {
                states: states.len(),
                rows: policy.len(),
            });
        }

        let action_count = action_transitions.len();
        for (state, row) in policy.iter().enumerate() {
            if row.len() != action_count {
                return Err(TraceError::PolicyRowDimensionMismatch {
                    state,
                    expected: action_count,
                    actual: row.len(),
                });
            }
            let mut sum = 0.0;
            for (action, probability) in row.iter().copied().enumerate() {
                if !probability.is_finite() {
                    return Err(TraceError::NonFiniteProbability {
                        row: state,
                        column: action,
                    });
                }
                if !(0.0..=1.0).contains(&probability) {
                    return Err(TraceError::ProbabilityOutOfRange {
                        row: state,
                        column: action,
                        value: probability,
                    });
                }
                sum += probability;
            }
            if (sum - 1.0).abs() > STOCHASTIC_TOLERANCE {
                return Err(TraceError::RowNotStochastic { row: state, sum });
            }
        }

        let mut validated_actions = Vec::with_capacity(action_count);
        for matrix in action_transitions {
            let action_kernel = MarkovKernel::new(states.clone(), matrix)?;
            validated_actions.push(action_kernel.transitions);
        }

        let n = states.len();
        let mut induced = vec![vec![0.0; n]; n];
        for state in 0..n {
            for action in 0..action_count {
                for next_state in 0..n {
                    induced[state][next_state] += policy[state][action]
                        * validated_actions[action][state][next_state];
                }
            }
        }

        Self::new(states, induced)
    }

    /// Construct the exact quotient chain for a strongly lumpable partition.
    ///
    /// Each inner vector is one block of base-state indices. Blocks must be
    /// non-empty, pairwise disjoint, and cover the entire state space.
    ///
    /// Strong lumpability requires that for every pair of states x,y in the
    /// same source block C and every destination block D:
    ///
    ///   sum_{z in D} P(x,z) == sum_{z in D} P(y,z)
    ///
    /// The quotient transition probability is this common value. This is
    /// state aggregation, not first-return tracing: it does not wait for a
    /// return to a subset and does not preserve raw holding times.
    pub fn quotient(
        &self,
        blocks: &[Vec<usize>],
    ) -> Result<MarkovKernel<usize>, TraceError> {
        if blocks.is_empty() {
            return Err(TraceError::EmptyPartition);
        }

        let n = self.states.len();
        let mut owner = vec![None; n];
        for (block_index, block) in blocks.iter().enumerate() {
            if block.is_empty() {
                return Err(TraceError::EmptyPartitionBlock { block: block_index });
            }
            for &state in block {
                if state >= n {
                    return Err(TraceError::PartitionStateOutOfBounds {
                        state,
                        state_count: n,
                    });
                }
                if owner[state].is_some() {
                    return Err(TraceError::DuplicatePartitionState { state });
                }
                owner[state] = Some(block_index);
            }
        }
        if let Some(state) = owner.iter().position(Option::is_none) {
            return Err(TraceError::IncompletePartition { state });
        }

        let block_count = blocks.len();
        let mut quotient = vec![vec![0.0; block_count]; block_count];

        for (source_block, states) in blocks.iter().enumerate() {
            let representative = states[0];
            for (destination_block, destination_states) in blocks.iter().enumerate() {
                let reference_probability: f64 = destination_states
                    .iter()
                    .map(|&destination| self.transitions[representative][destination])
                    .sum();
                quotient[source_block][destination_block] = reference_probability;

                for &state in states.iter().skip(1) {
                    let probability: f64 = destination_states
                        .iter()
                        .map(|&destination| self.transitions[state][destination])
                        .sum();
                    if (probability - reference_probability).abs() > STOCHASTIC_TOLERANCE {
                        return Err(TraceError::NonLumpablePartition {
                            block: source_block,
                            state,
                            representative,
                            destination_block,
                            probability,
                            representative_probability: reference_probability,
                        });
                    }
                }
            }
        }

        MarkovKernel::new((0..block_count).collect(), quotient)
    }

    /// Trace this chain to the ordered subset of state indices in visible.
    ///
    /// The result is the first-return chain on the selected observer window:
    /// P_WW + P_WH (I - P_HH)^(-1) P_HW.
    ///
    /// The hidden block must be transient (equivalently, the relevant
    /// fundamental matrix must exist). We fail closed on singular or
    /// numerically unstable systems; we never silently renormalize rows.
    pub fn trace(&self, visible: &[usize]) -> Result<TraceResult<S>, TraceError>
    where
        S: Clone,
    {
        let n = self.states.len();
        if visible.is_empty() {
            return Err(TraceError::EmptyWindow);
        }

        let mut selected = HashSet::with_capacity(visible.len());
        for &index in visible {
            if index >= n {
                return Err(TraceError::WindowIndexOutOfBounds {
                    index,
                    state_count: n,
                });
            }
            if !selected.insert(index) {
                return Err(TraceError::DuplicateWindowIndex { index });
            }
        }
        let all_hidden: Vec<usize> = (0..n).filter(|index| !selected.contains(index)).collect();

        // Only hidden states reachable from at least one visible start can
        // contribute to a first-return excursion. Unreachable closed classes
        // are irrelevant to this observer window and must not make (I-Q)
        // appear singular.
        let mut reachable = vec![false; n];
        let mut frontier = VecDeque::with_capacity(n);
        for &index in visible {
            reachable[index] = true;
            frontier.push_back(index);
        }
        while let Some(state) = frontier.pop_front() {
            for next_state in 0..n {
                if self.transitions[state][next_state] > 0.0 && !reachable[next_state] {
                    reachable[next_state] = true;
                    frontier.push_back(next_state);
                }
            }
        }

        let hidden: Vec<usize> = all_hidden
            .iter()
            .copied()
            .filter(|index| reachable[*index])
            .collect();

        let m = visible.len();
        let h = hidden.len();
        let mut a = vec![vec![0.0; m]; m];
        let mut b = vec![vec![0.0; h]; m];
        for i in 0..m {
            for j in 0..m {
                a[i][j] = self.transitions[visible[i]][visible[j]];
            }
            for j in 0..h {
                b[i][j] = self.transitions[visible[i]][hidden[j]];
            }
        }

        let mut expected_return_steps = vec![1.0; m];
        let mut max_linear_residual = 0.0;
        let mut max_componentwise_backward_error = 0.0;
        let mut min_abs_pivot = f64::INFINITY;

        if h > 0 {
            let mut system = vec![vec![0.0; h]; h];
            // The augmented right-hand side contains P_HW and a final column
            // of ones. The latter gives expected raw steps from hidden states
            // to the next visible return.
            let mut rhs = vec![vec![0.0; m + 1]; h];
            for i in 0..h {
                for j in 0..h {
                    system[i][j] = if i == j { 1.0 } else { 0.0 }
                        - self.transitions[hidden[i]][hidden[j]];
                }
                for j in 0..m {
                    rhs[i][j] = self.transitions[hidden[i]][visible[j]];
                }
                rhs[i][m] = 1.0;
            }

            let (solution, pivot, residual, backward_error) = solve_linear_system(system, rhs)?;
            min_abs_pivot = pivot;
            max_linear_residual = residual;
            max_componentwise_backward_error = backward_error;

            for i in 0..m {
                let mut hidden_excursion = 0.0;
                for k in 0..h {
                    hidden_excursion += b[i][k] * solution[k][m];
                    for j in 0..m {
                        a[i][j] += b[i][k] * solution[k][j];
                    }
                }
                expected_return_steps[i] = 1.0 + hidden_excursion;
            }
        }

        let mut max_row_sum_error = 0.0_f64;
        for (row_index, row) in a.iter().enumerate() {
            let sum: f64 = row.iter().sum();
            let minimum_entry = row.iter().copied().fold(f64::INFINITY, f64::min);
            let maximum_entry = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            max_row_sum_error = max_row_sum_error.max((sum - 1.0).abs());
            if !sum.is_finite()
                || !minimum_entry.is_finite()
                || !maximum_entry.is_finite()
                || minimum_entry < 0.0
                || maximum_entry > 1.0
                || (sum - 1.0).abs() > TRACE_TOLERANCE
            {
                return Err(TraceError::InvalidComputedKernel {
                    row: row_index,
                    sum,
                    minimum_entry,
                    maximum_entry,
                });
            }
        }

        let result_states = visible.iter().map(|&i| self.states[i].clone()).collect();
        let kernel = MarkovKernel {
            states: result_states,
            transitions: a,
        };

        Ok(TraceResult {
            kernel,
            visible_indices: visible.to_vec(),
            hidden_indices: all_hidden,
            effective_hidden_indices: hidden,
            expected_return_steps,
            diagnostics: TraceDiagnostics {
                max_row_sum_error,
                max_linear_residual,
                max_componentwise_backward_error,
                min_abs_pivot,
            },
        })
    }

    /// Compute the first-return duration distribution for every state in a window.
    ///
    /// probabilities[i][t - 1] is Pr(T = t | X_0 = visible[i]), where T is
    /// the number of raw transitions until the next return to the selected
    /// window. tail_probability[i] is Pr(T > horizon). The window must be
    /// a valid trace set (the hidden block must be transient).
    ///
    /// This exposes duration tails and destination-duration dependence that
    /// a single expected-return-time value cannot represent. The joint field
    /// is a finite-horizon Markov-renewal kernel over the visible states.
    pub fn return_time_distribution(
        &self,
        visible: &[usize],
        horizon: usize,
    ) -> Result<ReturnTimeDistribution, TraceError>
    where
        S: Clone,
    {
        if horizon == 0 {
            return Err(TraceError::EmptyHorizon);
        }

        let traced = self.trace(visible)?;
        let eventual_destinations = traced.kernel.transitions().to_vec();
        let hidden = traced.effective_hidden_indices;
        let m = visible.len();
        let h = hidden.len();
        let mut probabilities = vec![vec![0.0; horizon]; m];
        let mut joint_probabilities = vec![vec![vec![0.0; m]; horizon]; m];
        let mut tail_probability = vec![0.0; m];
        let mut tail_destination_probabilities = vec![vec![0.0; m]; m];

        for i in 0..m {
            let source = visible[i];

            // T = 1: preserve the joint probability of return state and time.
            for j in 0..m {
                joint_probabilities[i][0][j] = self.transitions[source][visible[j]];
            }
            probabilities[i][0] = joint_probabilities[i][0].iter().sum();

            if h > 0 {
                // After the first transition, this is the probability mass
                // distributed over hidden states.
                let mut hidden_mass: Vec<f64> = hidden
                    .iter()
                    .map(|&state| self.transitions[source][state])
                    .collect();

                for step in 2..=horizon {
                    // Jointly resolve the final hidden-to-visible transition.
                    for j in 0..m {
                        joint_probabilities[i][step - 1][j] = hidden_mass
                            .iter()
                            .enumerate()
                            .map(|(k, mass)| {
                                mass * self.transitions[hidden[k]][visible[j]]
                            })
                            .sum();
                    }
                    probabilities[i][step - 1] =
                        joint_probabilities[i][step - 1].iter().sum();

                    // Otherwise take another hidden-to-hidden transition.
                    if step < horizon {
                        let mut next_hidden_mass = vec![0.0; h];
                        for from in 0..h {
                            for to in 0..h {
                                next_hidden_mass[to] += hidden_mass[from]
                                    * self.transitions[hidden[from]][hidden[to]];
                            }
                        }
                        hidden_mass = next_hidden_mass;
                    }
                }
            }

            let accumulated: f64 = probabilities[i].iter().sum();
            let mut destination_tail = 0.0_f64;
            for j in 0..m {
                let observed: f64 = joint_probabilities[i]
                    .iter()
                    .map(|at_time| at_time[j])
                    .sum();
                let late = eventual_destinations[i][j] - observed;
                if !late.is_finite()
                    || late < -TRACE_TOLERANCE
                    || late > 1.0 + TRACE_TOLERANCE
                {
                    return Err(TraceError::InvalidComputedKernel {
                        row: i,
                        sum: accumulated,
                        minimum_entry: late,
                        maximum_entry: late,
                    });
                }
                tail_destination_probabilities[i][j] = late.max(0.0);
                destination_tail += late.max(0.0);
            }
            let tail = 1.0 - accumulated;
            if !tail.is_finite()
                || tail < -TRACE_TOLERANCE
                || tail > 1.0 + TRACE_TOLERANCE
                || (destination_tail - tail).abs() > TRACE_TOLERANCE
            {
                return Err(TraceError::InvalidComputedKernel {
                    row: i,
                    sum: accumulated + destination_tail,
                    minimum_entry: probabilities[i]
                        .iter()
                        .copied()
                        .fold(f64::INFINITY, f64::min),
                    maximum_entry: probabilities[i]
                        .iter()
                        .copied()
                        .fold(f64::NEG_INFINITY, f64::max),
                });
            }
            tail_probability[i] = destination_tail;
        }

        Ok(ReturnTimeDistribution {
            visible_indices: visible.to_vec(),
            horizon,
            probabilities,
            joint_probabilities,
            tail_probability,
            tail_destination_probabilities,
        })
    }

    /// Compute the first-hit distribution into an ordered target window from
    /// every state of the shared base process.
    ///
    /// Rows are indexed by every base-process starting state; columns follow
    /// the caller's target order. Rows are substochastic when the target is
    /// not reached almost surely. The missing mass is exposed as
    /// non_arrival_probability rather than silently renormalized.
    ///
    /// A start already in the target hits immediately (zero raw transitions).
    /// For all other starts, states that cannot reach the target are removed
    /// from the linear system, allowing unreachable closed classes to coexist
    /// with a well-defined handoff. Transitions into such non-reaching classes
    /// remain explicit non-arrival mass.
    pub fn first_hit(
        &self,
        target: &[usize],
    ) -> Result<FirstHitResult<S>, TraceError>
    where
        S: Clone,
    {
        let n = self.states.len();
        if target.is_empty() {
            return Err(TraceError::EmptyWindow);
        }

        let mut target_set = HashSet::with_capacity(target.len());
        for &index in target {
            if index >= n {
                return Err(TraceError::WindowIndexOutOfBounds {
                    index,
                    state_count: n,
                });
            }
            if !target_set.insert(index) {
                return Err(TraceError::DuplicateWindowIndex { index });
            }
        }

        // Reverse reachability identifies precisely the non-target states
        // from which some target state is reachable along positive-probability
        // edges. Closed classes that cannot reach the target are excluded.
        let mut can_reach_target = vec![false; n];
        let mut predecessors = vec![Vec::new(); n];
        for state in 0..n {
            for next_state in 0..n {
                if self.transitions[state][next_state] > 0.0 {
                    predecessors[next_state].push(state);
                }
            }
        }
        let mut frontier = VecDeque::with_capacity(n);
        for &index in target {
            can_reach_target[index] = true;
            frontier.push_back(index);
        }
        while let Some(state) = frontier.pop_front() {
            for &predecessor in &predecessors[state] {
                if !can_reach_target[predecessor] {
                    can_reach_target[predecessor] = true;
                    frontier.push_back(predecessor);
                }
            }
        }

        let eligible: Vec<usize> = (0..n)
            .filter(|index| !target_set.contains(index) && can_reach_target[*index])
            .collect();
        let m = target.len();
        let r = eligible.len();

        let mut probabilities = vec![vec![0.0; m]; n];
        let mut hit_probability = vec![0.0; n];
        let mut expected_steps_given_hit = vec![None; n];

        // First hit from a state already in the target is immediate.
        for (column, &state) in target.iter().enumerate() {
            probabilities[state][column] = 1.0;
            hit_probability[state] = 1.0;
            expected_steps_given_hit[state] = Some(0.0);
        }

        let mut max_linear_residual = 0.0_f64;
        let mut max_componentwise_backward_error = 0.0_f64;
        let mut min_abs_pivot = f64::INFINITY;

        if r > 0 {
            let mut system = vec![vec![0.0; r]; r];
            let mut rhs = vec![vec![0.0; m]; r];

            for i in 0..r {
                for j in 0..r {
                    system[i][j] = if i == j { 1.0 } else { 0.0 }
                        - self.transitions[eligible[i]][eligible[j]];
                }
                for j in 0..m {
                    rhs[i][j] = self.transitions[eligible[i]][target[j]];
                }
            }

            // H[i,j] = Pr_i(first target hit is target[j]).
            let (h, pivot_h, residual_h, backward_h) = solve_linear_system(system.clone(), rhs)?;
            min_abs_pivot = min_abs_pivot.min(pivot_h);
            max_linear_residual = max_linear_residual.max(residual_h);
            max_componentwise_backward_error = max_componentwise_backward_error.max(backward_h);

            let mut h_total = vec![vec![0.0; 1]; r];
            for i in 0..r {
                for j in 0..m {
                    probabilities[eligible[i]][j] = h[i][j];
                    h_total[i][0] += h[i][j];
                }
                hit_probability[eligible[i]] = h_total[i][0];
            }

            // G_i = E_i[T * 1{target is eventually hit}]. First-step
            // decomposition gives (I - Q) G = H * 1. Thus G/H is the
            // expected handoff duration conditional on eventual arrival.
            let (g, pivot_g, residual_g, backward_g) = solve_linear_system(system, h_total)?;
            min_abs_pivot = min_abs_pivot.min(pivot_g);
            max_linear_residual = max_linear_residual.max(residual_g);
            max_componentwise_backward_error = max_componentwise_backward_error.max(backward_g);

            for i in 0..r {
                let state = eligible[i];
                let probability = hit_probability[state];
                let minimum_entry = probabilities[state]
                    .iter()
                    .copied()
                    .fold(f64::INFINITY, f64::min);
                let maximum_entry = probabilities[state]
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max);

                if !probability.is_finite()
                    || probability < 0.0
                    || probability > 1.0
                    || minimum_entry < 0.0
                    || maximum_entry > 1.0
                {
                    return Err(TraceError::InvalidFirstHitDistribution {
                        row: state,
                        hit_probability: probability,
                        minimum_entry,
                        maximum_entry,
                    });
                }

                if probability > TRACE_TOLERANCE {
                    let conditional_steps = g[i][0] / probability;
                    if !conditional_steps.is_finite() || conditional_steps < 0.0 {
                        return Err(TraceError::InvalidExpectedDuration {
                            state,
                            value: conditional_steps,
                        });
                    }
                    expected_steps_given_hit[state] = Some(conditional_steps);
                }
            }
        }

        let non_arrival_probability: Vec<f64> = hit_probability
            .iter()
            .map(|probability| 1.0 - *probability)
            .collect();
        let max_mass_balance_error = hit_probability
            .iter()
            .zip(&non_arrival_probability)
            .map(|(hit, miss)| (*hit + *miss - 1.0).abs())
            .fold(0.0_f64, f64::max);

        Ok(FirstHitResult {
            target_states: target.iter().map(|&index| self.states[index].clone()).collect(),
            target_indices: target.to_vec(),
            probabilities,
            hit_probability,
            non_arrival_probability,
            expected_steps_given_hit,
            diagnostics: FirstHitDiagnostics {
                max_mass_balance_error,
                max_linear_residual,
                max_componentwise_backward_error,
                min_abs_pivot,
            },
        })
    }

    /// Return the destination/time law for first arrival in an ordered target
    /// window, from every state of the base process.
    ///
    /// joint_probabilities[start][t][target] is the probability that the
    /// first target visit occurs at raw transition count t and lands at the
    /// corresponding target state. t=0 records starts already in the target.
    ///
    /// tail_target_probabilities retains eventual destination mass whose
    /// first hit occurs strictly after the requested horizon. This is distinct
    /// from non_arrival_probability, which is the probability the target is
    /// never hit. The three regions (observed times, late arrivals, never
    /// arrives) sum to one for every start; no mass is silently renormalized.
    pub fn first_hit_time_distribution(
        &self,
        target: &[usize],
        horizon: usize,
    ) -> Result<FirstHitTimeDistribution<S>, TraceError>
    where
        S: Clone,
    {
        // Evaluate the compact phase-type representation at each requested
        // time. Its eventual law supplies destination-resolved late mass and
        // separate never-arrival probability.
        let phase = self.first_hit_phase_type(target)?;
        let n = self.state_count();
        let m = phase.target_indices.len();
        let joint_probabilities =
            phase.destination_probabilities_through_horizon(horizon);

        let mut tail_target_probabilities = vec![vec![0.0; m]; n];
        let mut tail_probability = vec![0.0; n];
        let mut max_mass_balance_error = 0.0_f64;

        for start in 0..n {
            for destination in 0..m {
                let observed: f64 = (0..=horizon)
                    .map(|time| joint_probabilities[start][time][destination])
                    .sum();
                let late = phase.eventual_probabilities[start][destination] - observed;
                if !late.is_finite()
                    || late < -TRACE_TOLERANCE
                    || late > 1.0 + TRACE_TOLERANCE
                {
                    return Err(TraceError::InvalidFirstHitTimeMass {
                        row: start,
                        observed_mass: observed,
                        tail_probability: late,
                        non_arrival_probability: phase.eventual_non_arrival_probability[start],
                    });
                }
                tail_target_probabilities[start][destination] = late.max(0.0);
                tail_probability[start] += late.max(0.0);
            }

            let observed_mass: f64 = joint_probabilities[start]
                .iter()
                .flat_map(|at_time| at_time.iter())
                .sum();
            let late_mass: f64 = tail_target_probabilities[start].iter().sum();
            let non_arrival = phase.eventual_non_arrival_probability[start];
            let mass_error = (observed_mass + late_mass + non_arrival - 1.0).abs();
            max_mass_balance_error = max_mass_balance_error.max(mass_error);

            if !mass_error.is_finite()
                || mass_error > TRACE_TOLERANCE
                || !non_arrival.is_finite()
                || non_arrival < -TRACE_TOLERANCE
                || non_arrival > 1.0 + TRACE_TOLERANCE
            {
                return Err(TraceError::InvalidFirstHitTimeMass {
                    row: start,
                    observed_mass,
                    tail_probability: late_mass,
                    non_arrival_probability: non_arrival,
                });
            }
        }

        Ok(FirstHitTimeDistribution {
            target_states: phase.target_states,
            target_indices: phase.target_indices,
            horizon,
            joint_probabilities,
            tail_target_probabilities,
            tail_probability,
            non_arrival_probability: phase.eventual_non_arrival_probability,
            expected_steps_given_hit: phase.expected_steps_given_hit,
            max_mass_balance_error,
        })
    }

    /// Construct a compact phase-type representation of the complete
    /// first-hit destination/time law. Unlike a finite-horizon PMF, this
    /// stores the transient subkernel Q and target absorption matrix B.
    ///
    /// For non-target start state s:
    ///   Pr(first hit at target j at t=1) = P(s,V_j)
    ///   Pr(first hit at target j at t>=2) = A_s Q^(t-2) B[:,j]
    /// where A_s is the one-step probability of entering the transient
    /// states that can reach the target. Transitions into states that cannot
    /// reach the target are retained as immediate non-arrival mass.
    ///
    /// This is an exact algebraic representation relative to the supplied
    /// finite Markov kernel; floating-point evaluation of powers/solves still
    /// inherits the numerical limitations documented for the reference solver.
    pub fn first_hit_phase_type(
        &self,
        target: &[usize],
    ) -> Result<FirstHitPhaseType<S>, TraceError>
    where
        S: Clone,
    {
        let eventual = self.first_hit(target)?;
        let n = self.state_count();
        let m = target.len();

        let mut target_column = vec![None; n];
        for (column, &state) in target.iter().enumerate() {
            target_column[state] = Some(column);
        }

        // Reverse reachability isolates the transient states that can reach
        // at least one target. States outside this set cannot subsequently
        // enter it, otherwise they would themselves be reverse-reachable.
        let mut can_reach_target = vec![false; n];
        let mut predecessors = vec![Vec::new(); n];
        for state in 0..n {
            for next_state in 0..n {
                if self.transitions[state][next_state] > 0.0 {
                    predecessors[next_state].push(state);
                }
            }
        }
        let mut frontier = VecDeque::with_capacity(n);
        for &state in target {
            can_reach_target[state] = true;
            frontier.push_back(state);
        }
        while let Some(state) = frontier.pop_front() {
            for &predecessor in &predecessors[state] {
                if !can_reach_target[predecessor] {
                    can_reach_target[predecessor] = true;
                    frontier.push_back(predecessor);
                }
            }
        }

        let transient_states: Vec<usize> = (0..n)
            .filter(|&state| target_column[state].is_none() && can_reach_target[state])
            .collect();
        let r = transient_states.len();
        let mut transient_index = vec![None; n];
        for (index, &state) in transient_states.iter().enumerate() {
            transient_index[state] = Some(index);
        }

        let mut transient_kernel = vec![vec![0.0; r]; r];
        let mut absorption_kernel = vec![vec![0.0; m]; r];
        let mut non_arrival_absorption_probabilities = vec![0.0; r];
        for (row, &state) in transient_states.iter().enumerate() {
            for next_state in 0..n {
                let probability = self.transitions[state][next_state];
                if let Some(column) = target_column[next_state] {
                    absorption_kernel[row][column] += probability;
                } else if let Some(column) = transient_index[next_state] {
                    transient_kernel[row][column] += probability;
                } else {
                    non_arrival_absorption_probabilities[row] += probability;
                }
            }
        }

        let mut time_zero_probabilities = vec![vec![0.0; m]; n];
        let mut one_step_target_probabilities = vec![vec![0.0; m]; n];
        let mut initial_transient_probabilities = vec![vec![0.0; r]; n];
        let mut immediate_non_arrival_probability = vec![0.0; n];

        for start in 0..n {
            if let Some(column) = target_column[start] {
                time_zero_probabilities[start][column] = 1.0;
                continue;
            }

            for next_state in 0..n {
                let probability = self.transitions[start][next_state];
                if let Some(column) = target_column[next_state] {
                    one_step_target_probabilities[start][column] += probability;
                } else if let Some(column) = transient_index[next_state] {
                    initial_transient_probabilities[start][column] += probability;
                } else {
                    immediate_non_arrival_probability[start] += probability;
                }
            }
        }

        Ok(FirstHitPhaseType {
            target_states: eventual.target_states,
            target_indices: eventual.target_indices,
            transient_states,
            transient_kernel,
            absorption_kernel,
            non_arrival_absorption_probabilities,
            time_zero_probabilities,
            one_step_target_probabilities,
            initial_transient_probabilities,
            immediate_non_arrival_probability,
            eventual_probabilities: eventual.probabilities,
            eventual_non_arrival_probability: eventual.non_arrival_probability,
            expected_steps_given_hit: eventual.expected_steps_given_hit,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TraceDiagnostics {
    pub max_row_sum_error: f64,
    pub max_linear_residual: f64,
    /// Maximum componentwise normalized backward error across all right-hand sides.
    pub max_componentwise_backward_error: f64,
    /// INFINITY when no hidden states are present and no solve is required.
    pub min_abs_pivot: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TraceResult<S> {
    pub kernel: MarkovKernel<S>,
    pub visible_indices: Vec<usize>,
    /// Every state excluded from the visible observer window.
    pub hidden_indices: Vec<usize>,
    /// Hidden states reachable from at least one visible start and therefore
    /// included in the first-return linear system.
    pub effective_hidden_indices: Vec<usize>,
    /// Expected number of raw transitions between consecutive visible returns.
    pub expected_return_steps: Vec<f64>,
    pub diagnostics: TraceDiagnostics,
}

/// Solve A X = B using Gaussian elimination with partial pivoting.
///
/// Returns (X, minimum absolute pivot, maximum absolute residual, maximum
/// componentwise normalized backward error). The pivot diagnostic is not a
/// condition-number estimate. The system and right-hand side are owned because
/// the solver performs elimination.
fn solve_linear_system(
    mut a: Vec<Vec<f64>>,
    mut b: Vec<Vec<f64>>,
) -> Result<(Vec<Vec<f64>>, f64, f64, f64), TraceError> {
    let n = a.len();
    if n == 0 {
        return Ok((Vec::new(), f64::INFINITY, 0.0, 0.0));
    }
    let rhs_columns = b.first().map_or(0, Vec::len);
    let original_a = a.clone();
    let original_b = b.clone();
    let scale = a
        .iter()
        .flat_map(|row| row.iter())
        .fold(0.0_f64, |acc, value| acc.max(value.abs()));
    let threshold = 64.0 * f64::EPSILON * scale.max(1.0) * n as f64;
    let mut min_abs_pivot = f64::INFINITY;

    for column in 0..n {
        let pivot_row = (column..n)
            .max_by(|&left, &right| {
                a[left][column]
                    .abs()
                    .partial_cmp(&a[right][column].abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .expect("non-empty pivot range");
        let pivot = a[pivot_row][column].abs();
        min_abs_pivot = min_abs_pivot.min(pivot);
        if !pivot.is_finite() || pivot <= threshold {
            return Err(TraceError::NonTransientHiddenBlock {
                pivot,
                threshold,
            });
        }
        if pivot_row != column {
            a.swap(pivot_row, column);
            b.swap(pivot_row, column);
        }

        let diagonal = a[column][column];
        for row in (column + 1)..n {
            let factor = a[row][column] / diagonal;
            a[row][column] = 0.0;
            for j in (column + 1)..n {
                a[row][j] -= factor * a[column][j];
            }
            for j in 0..rhs_columns {
                b[row][j] -= factor * b[column][j];
            }
        }
    }

    let mut x = vec![vec![0.0; rhs_columns]; n];
    for row in (0..n).rev() {
        for rhs_column in 0..rhs_columns {
            let mut value = b[row][rhs_column];
            for j in (row + 1)..n {
                value -= a[row][j] * x[j][rhs_column];
            }
            x[row][rhs_column] = value / a[row][row];
        }
    }

    let mut max_residual = 0.0_f64;
    let mut max_componentwise_backward_error = 0.0_f64;
    for i in 0..n {
        for j in 0..rhs_columns {
            let predicted: f64 = (0..n).map(|k| original_a[i][k] * x[k][j]).sum();
            let residual = (predicted - original_b[i][j]).abs();
            max_residual = max_residual.max(residual);

            // Componentwise backward error: |A*x-b| / (|A|*|x| + |b|).
            // Unlike an absolute residual, this is dimensionless and tracks
            // the scale of each equation and right-hand side independently.
            let denominator: f64 = (0..n)
                .map(|k| original_a[i][k].abs() * x[k][j].abs())
                .sum::<f64>()
                + original_b[i][j].abs();
            let component_error = if denominator > 0.0 {
                residual / denominator
            } else if residual == 0.0 {
                0.0
            } else {
                f64::INFINITY
            };
            max_componentwise_backward_error =
                max_componentwise_backward_error.max(component_error);
        }
    }
    if !max_residual.is_finite()
        || max_residual > 1.0e-8
        || !max_componentwise_backward_error.is_finite()
    {
        return Err(TraceError::NumericalInstability {
            residual: max_residual,
            backward_error: max_componentwise_backward_error,
        });
    }

    Ok((x, min_abs_pivot, max_residual, max_componentwise_backward_error))
}

#[derive(Debug, Clone, PartialEq)]
pub struct FirstHitDiagnostics {
    pub max_mass_balance_error: f64,
    pub max_linear_residual: f64,
    /// Maximum componentwise normalized backward error across all solves.
    pub max_componentwise_backward_error: f64,
    /// Minimum absolute elimination pivot; diagnostic only, not a condition number.
    pub min_abs_pivot: f64,
}

/// Compact phase-type representation of the first-hit destination/time law.
#[derive(Debug, Clone, PartialEq)]
pub struct FirstHitPhaseType<S> {
    pub target_states: Vec<S>,
    pub target_indices: Vec<usize>,
    /// Non-target states with a positive-probability path to the target.
    pub transient_states: Vec<usize>,
    /// Q = P[R,R], where R is transient relative to the target.
    pub transient_kernel: Vec<Vec<f64>>,
    /// B = P[R,V], preserving caller-supplied target order.
    pub absorption_kernel: Vec<Vec<f64>>,
    /// C[r] = P(r,U), the probability of entering the set U of states that
    /// cannot reach the target from each transient state r.
    pub non_arrival_absorption_probabilities: Vec<f64>,
    /// First-hit mass at t=0 for starts already in the target.
    pub time_zero_probabilities: Vec<Vec<f64>>,
    /// Direct first-hit mass at t=1 from every non-target base state.
    pub one_step_target_probabilities: Vec<Vec<f64>>,
    /// A_s = P[s,R], for every base-state start s.
    pub initial_transient_probabilities: Vec<Vec<f64>>,
    /// Immediate one-step mass into states that can never reach the target.
    /// Eventual non-arrival also includes paths that first enter R and later
    /// exit to a non-reaching closed class.
    pub immediate_non_arrival_probability: Vec<f64>,
    /// Exact eventual target-destination probabilities from the shared solver.
    pub eventual_probabilities: Vec<Vec<f64>>,
    pub eventual_non_arrival_probability: Vec<f64>,
    pub expected_steps_given_hit: Vec<Option<f64>>,
}

impl<S> FirstHitPhaseType<S> {
    /// Evaluate the first-hit destination probabilities at one raw transition
    /// count. Time zero is immediate occupancy; time one is direct absorption;
    /// later times use A * Q^(t-2) * B.
    pub fn destination_probabilities_at(&self, time: usize) -> Vec<Vec<f64>> {
        if time == 0 {
            return self.time_zero_probabilities.clone();
        }
        if time == 1 {
            return self.one_step_target_probabilities.clone();
        }

        let starts = self.initial_transient_probabilities.len();
        let transient = self.transient_states.len();
        let targets = self.target_indices.len();
        let mut mass = self.initial_transient_probabilities.clone();

        for _ in 0..(time - 2) {
            let mut next = vec![vec![0.0; transient]; starts];
            for start in 0..starts {
                for from in 0..transient {
                    for to in 0..transient {
                        next[start][to] +=
                            mass[start][from] * self.transient_kernel[from][to];
                    }
                }
            }
            mass = next;
        }

        let mut result = vec![vec![0.0; targets]; starts];
        for start in 0..starts {
            for from in 0..transient {
                for target in 0..targets {
                    result[start][target] +=
                        mass[start][from] * self.absorption_kernel[from][target];
                }
            }
        }
        result
    }

    /// Evaluate the complete destination/time PMF from t=0 through the
    /// requested horizon in one forward recurrence. This avoids recomputing
    /// Q powers independently for every time point.
    pub fn destination_probabilities_through_horizon(
        &self,
        horizon: usize,
    ) -> Vec<Vec<Vec<f64>>> {
        let starts = self.initial_transient_probabilities.len();
        let transient = self.transient_states.len();
        let targets = self.target_indices.len();
        let mut result = vec![vec![vec![0.0; targets]; horizon + 1]; starts];

        for start in 0..starts {
            for target in 0..targets {
                result[start][0][target] = self.time_zero_probabilities[start][target];
                if horizon >= 1 {
                    result[start][1][target] =
                        self.one_step_target_probabilities[start][target];
                }
            }
        }

        let mut mass = self.initial_transient_probabilities.clone();
        for time in 2..=horizon {
            for start in 0..starts {
                for from in 0..transient {
                    for target in 0..targets {
                        result[start][time][target] +=
                            mass[start][from] * self.absorption_kernel[from][target];
                    }
                }
            }

            if time < horizon {
                let mut next = vec![vec![0.0; transient]; starts];
                for start in 0..starts {
                    for from in 0..transient {
                        for to in 0..transient {
                            next[start][to] +=
                                mass[start][from] * self.transient_kernel[from][to];
                        }
                    }
                }
                mass = next;
            }
        }
        result
    }
}

/// Finite-horizon distribution of raw transitions between visible returns.
#[derive(Debug, Clone, PartialEq)]
pub struct ReturnTimeDistribution {
    pub visible_indices: Vec<usize>,
    /// Number of raw transitions represented by each row.
    pub horizon: usize,
    /// probabilities[i][t - 1] is Pr(T = t) from visible state i.
    pub probabilities: Vec<Vec<f64>>,
    /// joint_probabilities[i][t - 1][j] is Pr(T = t, X_T = visible[j] | X_0 = visible[i]).
    /// This is the finite-horizon Markov-renewal transition kernel.
    pub joint_probabilities: Vec<Vec<Vec<f64>>>,
    /// Probability that the next visible return occurs after the requested horizon.
    pub tail_probability: Vec<f64>,
    /// tail_destination_probabilities[i][j] is Pr(T > horizon, X_T=visible[j] | X_0=visible[i]).
    pub tail_destination_probabilities: Vec<Vec<f64>>,
}

/// First-hit handoff probabilities from every base-process state into a target window.
#[derive(Debug, Clone, PartialEq)]
pub struct FirstHitResult<S> {
    pub target_states: Vec<S>,
    pub target_indices: Vec<usize>,
    /// Substochastic rows: entry (i,j) is the probability that the first hit
    /// of the target window from base state i occurs at target state j.
    pub probabilities: Vec<Vec<f64>>,
    pub hit_probability: Vec<f64>,
    pub non_arrival_probability: Vec<f64>,
    /// Conditional expected raw transition count given that the target is hit.
    /// None means the target is not hit with positive probability.
    pub expected_steps_given_hit: Vec<Option<f64>>,
    pub diagnostics: FirstHitDiagnostics,
}

/// Time-resolved first-hit handoff law with explicit late-arrival and
/// never-arrival mass.
#[derive(Debug, Clone, PartialEq)]
pub struct FirstHitTimeDistribution<S> {
    pub target_states: Vec<S>,
    pub target_indices: Vec<usize>,
    /// Maximum elapsed raw transitions represented explicitly.
    pub horizon: usize,
    /// joint_probabilities[start][t][target], with t=0..=horizon.
    /// The t=0 slice captures starts already in the target set.
    pub joint_probabilities: Vec<Vec<Vec<f64>>>,
    /// Eventual first-hit destination probabilities occurring after horizon.
    pub tail_target_probabilities: Vec<Vec<f64>>,
    /// Sum over target destinations of the late-arrival mass.
    pub tail_probability: Vec<f64>,
    /// Probability of never reaching any target state.
    pub non_arrival_probability: Vec<f64>,
    /// Conditional expected raw transitions given eventual arrival.
    pub expected_steps_given_hit: Vec<Option<f64>>,
    /// Maximum error in observed + late + never-arrival mass conservation.
    pub max_mass_balance_error: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn color_chain() -> MarkovKernel<&'static str> {
        MarkovKernel::new(
            vec!["red", "green", "blue"],
            vec![
                vec![0.5, 0.25, 0.25],
                vec![0.25, 0.75, 0.0],
                vec![1.0 / 3.0, 2.0 / 3.0, 0.0],
            ],
        )
        .expect("canonical rational color-chain fixture is valid")
    }

    fn assert_matrix_close(actual: &[Vec<f64>], expected: &[Vec<f64>], tol: f64) {
        assert_eq!(actual.len(), expected.len());
        for (actual_row, expected_row) in actual.iter().zip(expected) {
            assert_eq!(actual_row.len(), expected_row.len());
            for (actual_value, expected_value) in actual_row.iter().zip(expected_row) {
                assert!((actual_value - expected_value).abs() <= tol,
                    "{actual_value} != {expected_value}");
            }
        }
    }

    #[test]
    fn linear_solver_reports_scale_normalized_backward_error() {
        let (solution, pivot, residual, backward) = solve_linear_system(
            vec![vec![4.0, 1.0], vec![1.0, 3.0]],
            vec![vec![1.0], vec![2.0]],
        ).unwrap();
        assert!((solution[0][0] - 1.0 / 11.0).abs() < 1.0e-12);
        assert!((solution[1][0] - 7.0 / 11.0).abs() < 1.0e-12);
        assert!(pivot > 0.0);
        assert!(residual < 1.0e-12);
        assert!(backward < 1.0e-14);
    }

    #[test]
    fn reproduces_2026_working_paper_red_green_trace() {
        let result = color_chain().trace(&[0, 1]).unwrap();
        assert_matrix_close(
            result.kernel.transitions(),
            &[vec![7.0 / 12.0, 5.0 / 12.0], vec![0.25, 0.75]],
            1.0e-12,
        );
    }

    #[test]
    fn reproduces_all_three_published_color_windows() {
        let chain = color_chain();
        let rg = chain.trace(&[0, 1]).unwrap();
        let rb = chain.trace(&[0, 2]).unwrap();
        let gb = chain.trace(&[1, 2]).unwrap();
        assert_matrix_close(
            rg.kernel.transitions(),
            &[vec![7.0 / 12.0, 5.0 / 12.0], vec![1.0 / 4.0, 3.0 / 4.0]],
            1.0e-12,
        );
        assert_matrix_close(
            rb.kernel.transitions(),
            &[vec![3.0 / 4.0, 1.0 / 4.0], vec![1.0, 0.0]],
            1.0e-12,
        );
        assert_matrix_close(
            gb.kernel.transitions(),
            &[vec![7.0 / 8.0, 1.0 / 8.0], vec![5.0 / 6.0, 1.0 / 6.0]],
            1.0e-12,
        );
    }

    #[test]
    fn tracing_every_state_is_identity() {
        let chain = color_chain();
        let result = chain.trace(&[0, 1, 2]).unwrap();
        assert_matrix_close(result.kernel.transitions(), chain.transitions(), 1.0e-12);
        assert!(result.expected_return_steps.iter().all(|steps| (*steps - 1.0).abs() < 1e-12));
    }

    #[test]
    fn policy_induced_kernel_mixes_action_conditioned_dynamics() {
        let action_0 = vec![
            vec![1.0, 0.0],
            vec![0.0, 1.0],
        ];
        let action_1 = vec![
            vec![0.0, 1.0],
            vec![1.0, 0.0],
        ];
        let induced = MarkovKernel::under_policy(
            vec!["left", "right"],
            vec![action_0, action_1],
            vec![vec![0.25, 0.75], vec![0.5, 0.5]],
        ).unwrap();

        assert_matrix_close(
            induced.transitions(),
            &[vec![0.25, 0.75], vec![0.5, 0.5]],
            1.0e-12,
        );

        let traced = induced.trace(&[0]).unwrap();
        assert!((traced.kernel.transitions()[0][0] - 1.0).abs() < 1.0e-12);
        assert!((traced.expected_return_steps[0] - 2.5).abs() < 1.0e-12);
    }

    #[test]
    fn policy_induced_kernel_rejects_invalid_policy_rows() {
        let actions = vec![
            vec![vec![1.0, 0.0], vec![0.0, 1.0]],
            vec![vec![0.0, 1.0], vec![1.0, 0.0]],
        ];
        let invalid = MarkovKernel::under_policy(
            vec![0, 1],
            actions.clone(),
            vec![vec![0.2, 0.2], vec![0.5, 0.5]],
        );
        assert!(matches!(invalid, Err(TraceError::RowNotStochastic { row: 0, .. })));

        let wrong_width = MarkovKernel::under_policy(
            vec![0, 1],
            actions,
            vec![vec![1.0], vec![0.5, 0.5]],
        );
        assert!(matches!(
            wrong_width,
            Err(TraceError::PolicyRowDimensionMismatch { state: 0, .. })
        ));
    }

    #[test]
    fn exact_quotient_accepts_strongly_lumpable_partition() {
        let chain = MarkovKernel::new(
            vec!["a", "b", "c", "d"],
            vec![
                vec![0.3, 0.3, 0.2, 0.2],
                vec![0.1, 0.5, 0.3, 0.1],
                vec![0.1, 0.1, 0.4, 0.4],
                vec![0.2, 0.0, 0.2, 0.6],
            ],
        ).unwrap();

        let quotient = chain.quotient(&[vec![0, 1], vec![2, 3]]).unwrap();
        assert_matrix_close(
            quotient.transitions(),
            &[vec![0.6, 0.4], vec![0.2, 0.8]],
            1.0e-12,
        );
    }

    #[test]
    fn exact_quotient_rejects_non_lumpable_partition() {
        let chain = MarkovKernel::new(
            vec![0, 1, 2, 3],
            vec![
                vec![0.3, 0.3, 0.2, 0.2],
                vec![0.1, 0.4, 0.3, 0.2],
                vec![0.1, 0.1, 0.4, 0.4],
                vec![0.2, 0.0, 0.2, 0.6],
            ],
        ).unwrap();

        assert!(matches!(
            chain.quotient(&[vec![0, 1], vec![2, 3]]),
            Err(TraceError::NonLumpablePartition { .. })
        ));
    }

    #[test]
    fn exact_quotient_rejects_incomplete_and_overlapping_partitions() {
        let chain = color_chain();
        assert!(matches!(
            chain.quotient(&[vec![0], vec![1]]),
            Err(TraceError::IncompletePartition { state: 2 })
        ));
        assert!(matches!(
            chain.quotient(&[vec![0, 1], vec![1, 2]]),
            Err(TraceError::DuplicatePartitionState { state: 1 })
        ));
        assert!(matches!(
            chain.quotient(&[vec![0], vec![], vec![1, 2]]),
            Err(TraceError::EmptyPartitionBlock { block: 1 })
        ));
    }

    #[test]
    fn queue_reachability_handles_long_hidden_path() {
        let n = 64;
        let mut transitions = vec![vec![0.0; n]; n];
        for state in 0..(n - 1) {
            transitions[state][state + 1] = 1.0;
        }
        transitions[n - 1][0] = 1.0;

        let chain = MarkovKernel::new((0..n).collect(), transitions).unwrap();
        let trace = chain.trace(&[0]).unwrap();
        assert!((trace.kernel.transitions()[0][0] - 1.0).abs() < 1.0e-12);
        assert!((trace.expected_return_steps[0] - n as f64).abs() < 1.0e-9);

        let duration = chain.return_time_distribution(&[0], n).unwrap();
        assert!((duration.probabilities[0][n - 1] - 1.0).abs() < 1.0e-12);
        assert!(duration.tail_probability[0].abs() < 1.0e-12);

        let handoff = chain.first_hit(&[n - 1]).unwrap();
        assert!((handoff.hit_probability[0] - 1.0).abs() < 1.0e-12);
        assert!((handoff.expected_steps_given_hit[0].unwrap() - (n - 1) as f64).abs() < 1.0e-9);
    }

    #[test]
    fn ignores_unreachable_closed_hidden_component() {
        let chain = MarkovKernel::new(
            vec!["visible-a", "visible-b", "unreachable-trap"],
            vec![
                vec![0.7, 0.3, 0.0],
                vec![0.4, 0.6, 0.0],
                vec![0.0, 0.0, 1.0],
            ],
        ).unwrap();

        let result = chain.trace(&[0, 1]).unwrap();
        assert_matrix_close(
            result.kernel.transitions(),
            &[vec![0.7, 0.3], vec![0.4, 0.6]],
            1.0e-12,
        );
        assert_eq!(result.hidden_indices, vec![2]);
        assert!(result.effective_hidden_indices.is_empty());
        assert_eq!(result.expected_return_steps, vec![1.0, 1.0]);
    }

    #[test]
    fn rejects_non_transient_hidden_class() {
        let chain = MarkovKernel::new(
            vec![0, 1],
            vec![vec![0.5, 0.5], vec![0.0, 1.0]],
        )
        .unwrap();
        assert!(matches!(chain.trace(&[0]), Err(TraceError::NonTransientHiddenBlock { .. })));
    }

    #[test]
    fn rejects_non_stochastic_input() {
        let result = MarkovKernel::new(vec![0, 1], vec![vec![0.2, 0.2], vec![0.5, 0.5]]);
        assert!(matches!(result, Err(TraceError::RowNotStochastic { .. })));
    }

    #[test]
    fn return_time_distribution_matches_color_chain_exact_fixture() {
        let result = color_chain().return_time_distribution(&[0, 1], 4).unwrap();
        assert!((result.probabilities[0][0] - 0.75).abs() < 1e-12);
        assert!((result.probabilities[0][1] - 0.25).abs() < 1e-12);
        assert!(result.probabilities[0][2].abs() < 1e-12);
        assert!((result.joint_probabilities[0][0][0] - 0.5).abs() < 1e-12);
        assert!((result.joint_probabilities[0][0][1] - 0.25).abs() < 1e-12);
        assert!((result.joint_probabilities[0][1][0] - 1.0 / 12.0).abs() < 1e-12);
        assert!((result.joint_probabilities[0][1][1] - 1.0 / 6.0).abs() < 1e-12);
        assert!((result.probabilities[1][0] - 1.0).abs() < 1e-12);
        assert!(result.tail_probability[0].abs() < 1e-12);
        assert!(result.tail_probability[1].abs() < 1e-12);
    }

    #[test]
    fn return_time_distribution_exposes_geometric_tail() {
        let chain = MarkovKernel::new(
            vec!["visible", "hidden"],
            vec![vec![0.5, 0.5], vec![0.5, 0.5]],
        ).unwrap();
        let result = chain.return_time_distribution(&[0], 3).unwrap();
        assert!((result.probabilities[0][0] - 0.5).abs() < 1e-12);
        assert!((result.probabilities[0][1] - 0.25).abs() < 1e-12);
        assert!((result.probabilities[0][2] - 0.125).abs() < 1e-12);
        assert!((result.tail_probability[0] - 0.125).abs() < 1e-12);
        let traced = chain.trace(&[0]).unwrap();
        assert!((traced.expected_return_steps[0] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn return_time_distribution_rejects_zero_horizon() {
        let result = color_chain().return_time_distribution(&[0, 1], 0);
        assert!(matches!(result, Err(TraceError::EmptyHorizon)));
    }

    #[test]
    fn first_hit_handoff_records_conditional_duration() {
        let chain = MarkovKernel::new(
            vec!["a", "b", "c", "d"],
            vec![
                vec![0.0, 0.5, 0.5, 0.0],
                vec![0.0, 0.5, 0.5, 0.0],
                vec![0.0, 0.0, 0.0, 1.0],
                vec![0.0, 0.0, 0.0, 1.0],
            ],
        ).unwrap();

        let result = chain.first_hit(&[3]).unwrap();
        assert!((result.hit_probability[0] - 1.0).abs() < 1e-12);
        assert!((result.hit_probability[1] - 1.0).abs() < 1e-12);
        assert!((result.expected_steps_given_hit[0].unwrap() - 3.0).abs() < 1e-12);
        assert!((result.expected_steps_given_hit[1].unwrap() - 3.0).abs() < 1e-12);
        assert_eq!(result.expected_steps_given_hit[3], Some(0.0));
    }

    #[test]
    fn first_hit_preserves_non_arrival_mass_from_closed_hidden_class() {
        let chain = MarkovKernel::new(
            vec!["start", "trap", "target"],
            vec![
                vec![0.0, 0.5, 0.5],
                vec![0.0, 1.0, 0.0],
                vec![0.0, 0.0, 1.0],
            ],
        ).unwrap();

        let result = chain.first_hit(&[2]).unwrap();
        assert!((result.hit_probability[0] - 0.5).abs() < 1e-12);
        assert!((result.non_arrival_probability[0] - 0.5).abs() < 1e-12);
        assert_eq!(result.hit_probability[1], 0.0);
        assert_eq!(result.expected_steps_given_hit[1], None);
        assert_eq!(result.expected_steps_given_hit[2], Some(0.0));
        assert!((result.probabilities[0][0] - 0.5).abs() < 1e-12);
    }

    #[test]
    fn first_hit_handles_target_order_and_unreachable_traps() {
        let chain = MarkovKernel::new(
            vec!["s", "x", "y", "trap"],
            vec![
                vec![0.0, 0.25, 0.25, 0.5],
                vec![0.0, 1.0, 0.0, 0.0],
                vec![0.0, 0.0, 1.0, 0.0],
                vec![0.0, 0.0, 0.0, 1.0],
            ],
        ).unwrap();

        let result = chain.first_hit(&[2, 1]).unwrap();
        assert!((result.probabilities[0][0] - 0.25).abs() < 1e-12);
        assert!((result.probabilities[0][1] - 0.25).abs() < 1e-12);
        assert!((result.hit_probability[0] - 0.5).abs() < 1e-12);
        assert!((result.non_arrival_probability[0] - 0.5).abs() < 1e-12);
        assert_eq!(result.target_states, vec!["y", "x"]);
    }

    #[test]
    fn return_time_distribution_preserves_destination_in_the_late_tail() {
        let chain = MarkovKernel::new(
            vec!["start", "target-a", "target-b", "hidden"],
            vec![
                vec![0.0, 0.25, 0.25, 0.5],
                vec![0.0, 1.0, 0.0, 0.0],
                vec![0.0, 0.0, 1.0, 0.0],
                vec![0.0, 0.25, 0.25, 0.5],
            ],
        ).unwrap();

        let result = chain.return_time_distribution(&[0, 1, 2], 3).unwrap();
        assert!((result.joint_probabilities[0][0][1] - 0.25).abs() < 1.0e-12);
        assert!((result.joint_probabilities[0][1][1] - 0.125).abs() < 1.0e-12);
        assert!((result.joint_probabilities[0][2][1] - 0.0625).abs() < 1.0e-12);
        assert!((result.tail_destination_probabilities[0][1] - 0.0625).abs() < 1.0e-12);
        assert!((result.tail_destination_probabilities[0][2] - 0.0625).abs() < 1.0e-12);
        assert!((result.tail_probability[0] - 0.125).abs() < 1.0e-12);
        assert!((result.tail_destination_probabilities[0].iter().sum::<f64>() - result.tail_probability[0]).abs() < 1.0e-12);
    }

    #[test]
    fn phase_type_handoff_matches_finite_horizon_first_hit_law() {
        let chain = MarkovKernel::new(
            vec!["start", "target", "trap"],
            vec![
                vec![0.5, 0.25, 0.25],
                vec![0.0, 1.0, 0.0],
                vec![0.0, 0.0, 1.0],
            ],
        ).unwrap();

        let phase = chain.first_hit_phase_type(&[1]).unwrap();
        let finite = chain.first_hit_time_distribution(&[1], 5).unwrap();
        assert_eq!(phase.transient_states, vec![0]);
        assert!((phase.transient_kernel[0][0] - 0.5).abs() < 1.0e-12);
        assert!((phase.absorption_kernel[0][0] - 0.25).abs() < 1.0e-12);
        assert!((phase.immediate_non_arrival_probability[0] - 0.25).abs() < 1.0e-12);
        assert!((phase.non_arrival_absorption_probabilities[0] - 0.25).abs() < 1.0e-12);
        assert!((phase.transient_kernel[0][0]
            + phase.absorption_kernel[0][0]
            + phase.non_arrival_absorption_probabilities[0] - 1.0).abs() < 1.0e-12);
        assert!((phase.eventual_non_arrival_probability[0] - 0.5).abs() < 1.0e-12);

        let through_horizon = phase.destination_probabilities_through_horizon(5);
        for time in 0..=5 {
            let phase_mass = phase.destination_probabilities_at(time);
            let finite_mass: Vec<Vec<f64>> = finite
                .joint_probabilities
                .iter()
                .map(|start| vec![start[time][0]])
                .collect();
            assert_matrix_close(&phase_mass, &finite_mass, 1.0e-12);
            let recurrence_mass: Vec<Vec<f64>> = through_horizon
                .iter()
                .map(|start| vec![start[time][0]])
                .collect();
            assert_matrix_close(&recurrence_mass, &finite_mass, 1.0e-12);
        }

        // The target is immediate at t=0; the closed trap never arrives.
        assert!((phase.destination_probabilities_at(0)[1][0] - 1.0).abs() < 1.0e-12);
        assert_eq!(phase.destination_probabilities_at(5)[2][0], 0.0);
        assert_eq!(phase.eventual_non_arrival_probability[2], 1.0);
    }

    #[test]
    fn phase_type_handoff_preserves_target_order_and_all_start_rows() {
        let chain = MarkovKernel::new(
            vec!["start", "x", "y", "trap"],
            vec![
                vec![0.0, 0.25, 0.25, 0.5],
                vec![0.5, 0.5, 0.0, 0.0],
                vec![0.5, 0.0, 0.5, 0.0],
                vec![0.0, 0.0, 0.0, 1.0],
            ],
        ).unwrap();

        let phase = chain.first_hit_phase_type(&[2, 1]).unwrap();
        assert_eq!(phase.target_states, vec!["y", "x"]);
        assert_eq!(phase.target_indices, vec![2, 1]);
        assert_eq!(phase.destination_probabilities_at(0)[2], vec![1.0, 0.0]);
        assert_eq!(phase.destination_probabilities_at(0)[1], vec![0.0, 1.0]);
        let at_one = phase.destination_probabilities_at(1);
        assert_eq!(at_one[0], vec![0.25, 0.25]);
        assert_eq!(phase.eventual_non_arrival_probability[3], 1.0);
    }

    #[test]
    fn first_hit_time_distribution_separates_observed_tail_and_never_arrival() {
        let chain = MarkovKernel::new(
            vec!["start", "target", "trap"],
            vec![
                vec![0.5, 0.25, 0.25],
                vec![0.0, 1.0, 0.0],
                vec![0.0, 0.0, 1.0],
            ],
        ).unwrap();

        let result = chain.first_hit_time_distribution(&[1], 3).unwrap();
        assert_eq!(result.horizon, 3);
        assert!((result.joint_probabilities[0][0][0]).abs() < 1.0e-12);
        assert!((result.joint_probabilities[0][1][0] - 0.25).abs() < 1.0e-12);
        assert!((result.joint_probabilities[0][2][0] - 0.125).abs() < 1.0e-12);
        assert!((result.joint_probabilities[0][3][0] - 0.0625).abs() < 1.0e-12);
        assert!((result.tail_target_probabilities[0][0] - 0.0625).abs() < 1.0e-12);
        assert!((result.tail_probability[0] - 0.0625).abs() < 1.0e-12);
        assert!((result.non_arrival_probability[0] - 0.5).abs() < 1.0e-12);
        assert!(result.max_mass_balance_error < 1.0e-12);

        // A target start is an immediate hit at t=0.
        assert!((result.joint_probabilities[1][0][0] - 1.0).abs() < 1.0e-12);
        assert_eq!(result.tail_probability[1], 0.0);
        assert_eq!(result.non_arrival_probability[1], 0.0);

        // A closed class that cannot reach the target is never-arrival mass.
        assert!(result.joint_probabilities[2].iter().flatten().all(|p| *p == 0.0));
        assert_eq!(result.tail_probability[2], 0.0);
        assert_eq!(result.non_arrival_probability[2], 1.0);
    }

    #[test]
    fn first_hit_time_distribution_preserves_target_order_and_zero_horizon_tail() {
        let chain = MarkovKernel::new(
            vec!["start", "x", "y", "trap"],
            vec![
                vec![0.0, 0.25, 0.25, 0.5],
                vec![0.5, 0.5, 0.0, 0.0],
                vec![0.5, 0.0, 0.5, 0.0],
                vec![0.0, 0.0, 0.0, 1.0],
            ],
        ).unwrap();

        let result = chain.first_hit_time_distribution(&[2, 1], 0).unwrap();
        assert_eq!(result.target_states, vec!["y", "x"]);
        assert_eq!(result.joint_probabilities[0][0], vec![0.0, 0.0]);
        assert!((result.tail_target_probabilities[0][0] - 0.25).abs() < 1.0e-12);
        assert!((result.tail_target_probabilities[0][1] - 0.25).abs() < 1.0e-12);
        assert!((result.tail_probability[0] - 0.5).abs() < 1.0e-12);
        assert!((result.non_arrival_probability[0] - 0.5).abs() < 1.0e-12);
    }

    #[test]
    fn trace_stationary_distribution_is_restricted_base_stationary_law() {
        let chain = MarkovKernel::new(
            vec![0, 1, 2, 3],
            vec![
                vec![0.40, 0.20, 0.10, 0.30],
                vec![0.10, 0.50, 0.20, 0.20],
                vec![0.20, 0.10, 0.40, 0.30],
                vec![0.25, 0.25, 0.25, 0.25],
            ],
        ).unwrap();

        // Power iteration computes the unique stationary row vector for this
        // strictly positive fixture.
        let n = chain.state_count();
        let mut stationary = vec![1.0 / n as f64; n];
        for _ in 0..20_000 {
            let mut next = vec![0.0; n];
            for i in 0..n {
                for j in 0..n {
                    next[j] += stationary[i] * chain.transitions()[i][j];
                }
            }
            stationary = next;
        }

        let visible = [0, 1];
        let visible_mass: f64 = visible.iter().map(|&i| stationary[i]).sum();
        let restricted = [
            stationary[visible[0]] / visible_mass,
            stationary[visible[1]] / visible_mass,
        ];
        let traced = chain.trace(&visible).unwrap().kernel;
        for target in 0..2 {
            let next_mass = (0..2)
                .map(|source| restricted[source] * traced.transitions()[source][target])
                .sum::<f64>();
            assert!((next_mass - restricted[target]).abs() < 1.0e-11);
        }
    }

    #[test]
    fn preserves_trace_tower_for_nested_windows() {
        let chain = MarkovKernel::new(
            vec![0, 1, 2, 3],
            vec![
                vec![0.40, 0.20, 0.10, 0.30],
                vec![0.10, 0.50, 0.20, 0.20],
                vec![0.20, 0.10, 0.40, 0.30],
                vec![0.25, 0.25, 0.25, 0.25],
            ],
        )
        .unwrap();

        let via_intermediate = chain.trace(&[0, 1, 2]).unwrap().kernel.trace(&[0, 1]).unwrap();
        let direct = chain.trace(&[0, 1]).unwrap();
        assert_matrix_close(
            via_intermediate.kernel.transitions(),
            direct.kernel.transitions(),
            1.0e-11,
        );
    }
}
