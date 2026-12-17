//! Finite-state first-return trace kernels.
//!
//! This crate implements the numerical core only. Policy hierarchies,
//! optimization objectives, and visualizations are deliberately separate so
//! that mathematical trace semantics cannot be changed by a UI or agent layer.

use std::collections::HashSet;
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
    DuplicateWindowIndex { index: usize },
    WindowIndexOutOfBounds { index: usize, state_count: usize },
    NonTransientHiddenBlock { pivot: f64, threshold: f64 },
    InvalidComputedKernel {
        row: usize,
        sum: f64,
        minimum_entry: f64,
        maximum_entry: f64,
    },
    NumericalInstability { residual: f64 },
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
            Self::NumericalInstability { residual } => {
                write!(f, "linear solve residual {residual:e} exceeds tolerance")
            }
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
        let hidden: Vec<usize> = (0..n).filter(|index| !selected.contains(index)).collect();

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

            let (solution, pivot, residual) = solve_linear_system(system, rhs)?;
            min_abs_pivot = pivot;
            max_linear_residual = residual;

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
            hidden_indices: hidden,
            expected_return_steps,
            diagnostics: TraceDiagnostics {
                max_row_sum_error,
                max_linear_residual,
                min_abs_pivot,
            },
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TraceDiagnostics {
    pub max_row_sum_error: f64,
    pub max_linear_residual: f64,
    /// INFINITY when no hidden states are present and no solve is required.
    pub min_abs_pivot: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TraceResult<S> {
    pub kernel: MarkovKernel<S>,
    pub visible_indices: Vec<usize>,
    pub hidden_indices: Vec<usize>,
    /// Expected number of raw transitions between consecutive visible returns.
    pub expected_return_steps: Vec<f64>,
    pub diagnostics: TraceDiagnostics,
}

/// Solve A X = B using Gaussian elimination with partial pivoting.
///
/// Returns (X, minimum absolute pivot, maximum absolute residual). The system
/// and right-hand side are owned because the solver performs elimination.
fn solve_linear_system(
    mut a: Vec<Vec<f64>>,
    mut b: Vec<Vec<f64>>,
) -> Result<(Vec<Vec<f64>>, f64, f64), TraceError> {
    let n = a.len();
    if n == 0 {
        return Ok((Vec::new(), f64::INFINITY, 0.0));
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
    for i in 0..n {
        for j in 0..rhs_columns {
            let predicted: f64 = (0..n).map(|k| original_a[i][k] * x[k][j]).sum();
            max_residual = max_residual.max((predicted - original_b[i][j]).abs());
        }
    }
    if !max_residual.is_finite() || max_residual > 1.0e-8 {
        return Err(TraceError::NumericalInstability {
            residual: max_residual,
        });
    }

    Ok((x, min_abs_pivot, max_residual))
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
