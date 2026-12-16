//! Exact small-instance oracle for robust decisions under unidentified source dependence.
//!
//! Given state-conditional source marginals, this module optimizes over every
//! joint coupling consistent with those marginals. It deliberately does not
//! assume conditional independence. It is a bounded benchmark oracle, not a
//! production scheduler or a general-purpose LP package.
//!
//! Joint profiles use source-major lexicographic order (the last source varies
//! fastest). `action_by_joint_profile` follows that order.
//!
//! The LP is solved independently for each hidden state because the admissible
//! coupling set is a Cartesian product across state-conditional channels.
//! For a fixed deterministic policy, the adversary therefore maximizes each
//! state's expected loss separately and the evaluator weights those optima by
//! the declared state prior.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt::{self, Display, Formatter};

const TOLERANCE: f64 = 1.0e-9;
const WITNESS_TOLERANCE: f64 = 2.0e-7;
const MAX_STATES: usize = 8;
const MAX_SOURCES: usize = 8;
const MAX_ACTIONS: usize = 8;
const MAX_OUTCOMES_PER_SOURCE: usize = 8;
const MAX_JOINT_CELLS: usize = 256;
const MAX_POLICY_ENUMERATION: u64 = 65_536;
const MAX_SIMPLEX_PIVOTS: usize = 200_000;

#[derive(Clone, Debug, PartialEq)]
pub struct StatePrior {
    pub state_id: String,
    pub probability: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MarginalOutcome {
    pub outcome_id: String,
    /// P(outcome | state), keyed by every state in the problem.
    pub probability_by_state: BTreeMap<String, f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SourceMarginal {
    pub source_id: String,
    pub outcomes: Vec<MarginalOutcome>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CouplingProblem {
    pub states: Vec<StatePrior>,
    pub sources: Vec<SourceMarginal>,
    pub action_ids: Vec<String>,
    /// loss_by_action_state[action_id][state_id], bounded to [0, 1].
    pub loss_by_action_state: BTreeMap<String, BTreeMap<String, f64>>,
}

/// Closed interval for one state-conditional source marginal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProbabilityInterval {
    pub lower: f64,
    pub upper: f64,
}

/// One outcome's interval-bounded marginal probability for every state.
#[derive(Clone, Debug, PartialEq)]
pub struct IntervalMarginalOutcome {
    pub outcome_id: String,
    pub bounds_by_state: BTreeMap<String, ProbabilityInterval>,
}

/// A source whose state-conditional marginals are only interval-identified.
#[derive(Clone, Debug, PartialEq)]
pub struct IntervalSourceMarginal {
    pub source_id: String,
    pub outcomes: Vec<IntervalMarginalOutcome>,
}

/// Caller-declared calibration provenance for the interval bounds.
///
/// This record is validated for completeness and included in every result.
/// The evaluator does not independently verify the dataset, method, sampling
/// design, multiplicity correction, or nominal coverage claim.
#[derive(Clone, Debug, PartialEq)]
pub struct CalibrationStratum {
    pub source_id: String,
    pub state_id: String,
    pub sample_size: usize,
    pub sampling_unit_id: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MarginalCalibrationReceipt {
    pub calibration_id: String,
    pub method_id: String,
    pub dataset_sha256: String,
    /// Declared assumption required by the interval construction.
    pub sampling_assumption_id: String,
    /// Exactly one declared calibration stratum for each source × state pair.
    pub strata: Vec<CalibrationStratum>,
    pub simultaneous_scope_sha256: String,
    pub multiplicity_method_id: String,
    pub nominal_simultaneous_coverage: f64,
}

/// Outcome alphabet for one calibration source. Outcome order is preserved and
/// defines the source's coordinate order in joint signal profiles.
#[derive(Clone, Debug, PartialEq)]
pub struct SourceOutcomeDefinition {
    pub source_id: String,
    pub outcome_ids: Vec<String>,
}

/// Observed counts for one source/state calibration stratum.
#[derive(Clone, Debug, PartialEq)]
pub struct MultinomialCalibrationStratumCounts {
    pub source_id: String,
    pub state_id: String,
    pub sample_size: usize,
    pub sampling_unit_id: String,
    pub counts_by_outcome: BTreeMap<String, usize>,
}

/// Inputs needed to construct simultaneous Hoeffding/union-bound intervals.
/// The IID assumption is a caller attestation; the builder does not inspect
/// the data-collection process.
#[derive(Clone, Debug, PartialEq)]
pub struct HoeffdingCalibrationConfig {
    pub calibration_id: String,
    pub dataset_sha256: String,
    pub simultaneous_scope_sha256: String,
    pub nominal_simultaneous_coverage: f64,
    pub iid_sampling_assumption_attested: bool,
}

/// Reproducible output of a simultaneous finite-sample interval construction.
#[derive(Clone, Debug, PartialEq)]
pub struct SimultaneousIntervalConstruction {
    pub problem: BoundedCouplingProblem,
    pub probability_cell_count: usize,
    pub familywise_alpha: f64,
    /// Maximum half-width among all constructed source/state/outcome intervals.
    pub maximum_half_width: f64,
    /// Coverage lower bound conditional on the declared sampling assumptions.
    pub conditional_simultaneous_coverage_lower_bound: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SimultaneousMarginalIntervalMethod {
    Hoeffding,
    ClopperPearson,
}

/// Robust coupling problem when each source marginal is known only within
/// caller-declared bounds. The ambiguity set includes both marginal
/// uncertainty and arbitrary cross-source dependence.
#[derive(Clone, Debug, PartialEq)]
pub struct BoundedCouplingProblem {
    pub states: Vec<StatePrior>,
    pub sources: Vec<IntervalSourceMarginal>,
    pub action_ids: Vec<String>,
    pub loss_by_action_state: BTreeMap<String, BTreeMap<String, f64>>,
    pub calibration: MarginalCalibrationReceipt,
}

/// Marginal probabilities induced by one returned joint-coupling witness.
#[derive(Clone, Debug, PartialEq)]
pub struct BoundedMarginalWitness {
    pub source_id: String,
    pub probabilities_by_outcome: Vec<f64>,
}

/// Worst-case joint coupling for a single hidden state under interval bounds.
#[derive(Clone, Debug, PartialEq)]
pub struct BoundedStateCouplingWitness {
    pub state_id: String,
    pub worst_case_expected_loss: f64,
    pub joint_probabilities: Vec<f64>,
    pub marginal_witnesses: Vec<BoundedMarginalWitness>,
    pub simplex_pivots: usize,
}

/// Evaluation under the union of all joint couplings satisfying the declared
/// state-conditional source marginal intervals.
#[derive(Clone, Debug, PartialEq)]
pub struct BoundedRobustPolicyEvaluation {
    pub policy_id: String,
    pub worst_case_expected_loss: f64,
    pub calibration: MarginalCalibrationReceipt,
    /// Exact source/outcome/state bounds used by this evaluation.
    pub source_marginal_bounds: Vec<IntervalSourceMarginal>,
    pub state_witnesses: Vec<BoundedStateCouplingWitness>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BoundedOptimalPolicyResult {
    pub policy: DeterministicPolicy,
    pub evaluation: BoundedRobustPolicyEvaluation,
    pub policies_evaluated: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DeterministicPolicy {
    pub policy_id: String,
    /// One action ID per joint signal profile in canonical profile order.
    pub action_by_joint_profile: Vec<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StateCouplingWitness {
    pub state_id: String,
    pub worst_case_expected_loss: f64,
    /// Joint probabilities in canonical joint-profile order.
    pub joint_probabilities: Vec<f64>,
    pub simplex_pivots: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RobustPolicyEvaluation {
    pub policy_id: String,
    /// Supremum expected loss over all state-conditional couplings consistent
    /// with the declared source marginals.
    pub worst_case_expected_loss: f64,
    pub state_witnesses: Vec<StateCouplingWitness>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct OptimalPolicyResult {
    pub policy: DeterministicPolicy,
    pub evaluation: RobustPolicyEvaluation,
    pub policies_evaluated: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BestSingleSourceResult {
    pub source_id: String,
    pub policy: DeterministicPolicy,
    pub evaluation: RobustPolicyEvaluation,
    pub policies_evaluated: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct IndependencePoolingResult {
    pub policy: DeterministicPolicy,
    /// Expected loss under the product coupling assumed by this baseline.
    pub independence_assumption_expected_loss: f64,
    /// The same policy evaluated against all couplings, not just independence.
    pub robust_evaluation: RobustPolicyEvaluation,
}

#[derive(Clone, Debug, PartialEq)]
pub enum CouplingError {
    EmptyCollection(&'static str),
    TooMany {
        field: &'static str,
        count: usize,
        maximum: usize,
    },
    EmptyIdentifier(&'static str),
    DuplicateIdentifier {
        field: &'static str,
        id: String,
    },
    UnknownState {
        field: &'static str,
        id: String,
    },
    MissingStateProbability {
        source_id: String,
        outcome_id: String,
        state_id: String,
    },
    InvalidProbability {
        field: String,
        value: f64,
    },
    ProbabilityMassNotNormalized {
        source_id: String,
        state_id: String,
        sum: f64,
    },
    InvalidLoss {
        action_id: String,
        state_id: String,
        value: f64,
    },
    MissingLoss {
        action_id: String,
        state_id: String,
    },
    JointSpaceTooLarge {
        cells: usize,
        maximum: usize,
    },
    PolicyLengthMismatch {
        expected: usize,
        actual: usize,
    },
    UnknownPolicyAction(String),
    PolicySpaceTooLarge {
        policies: u64,
        maximum: u64,
    },
    InfeasibleCoupling,
    UnboundedCoupling,
    SimplexIterationLimit,
    NumericalFailure(&'static str),
    InvalidProbabilityInterval {
        source_id: String,
        outcome_id: String,
        state_id: String,
        lower: f64,
        upper: f64,
    },
    MarginalIntervalsInfeasible {
        source_id: String,
        state_id: String,
        lower_sum: f64,
        upper_sum: f64,
    },
    InvalidCalibrationReceipt(&'static str),
    InvalidCalibrationCoverage(f64),
}

impl Display for CouplingError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl Error for CouplingError {}

#[derive(Clone, Debug)]
struct Layout {
    profiles: Vec<Vec<usize>>,
    radices: Vec<usize>,
}

fn valid_id(value: &str, field: &'static str) -> Result<(), CouplingError> {
    if value.trim().is_empty() {
        return Err(CouplingError::EmptyIdentifier(field));
    }
    Ok(())
}

fn checked_product(values: &[usize]) -> Option<usize> {
    values
        .iter()
        .try_fold(1usize, |acc, value| acc.checked_mul(*value))
}

fn enumerate_profiles(
    radices: &[usize],
    depth: usize,
    current: &mut Vec<usize>,
    out: &mut Vec<Vec<usize>>,
) {
    if depth == radices.len() {
        out.push(current.clone());
        return;
    }
    for value in 0..radices[depth] {
        current.push(value);
        enumerate_profiles(radices, depth + 1, current, out);
        current.pop();
    }
}

fn validate_problem(problem: &CouplingProblem) -> Result<Layout, CouplingError> {
    if problem.states.is_empty() {
        return Err(CouplingError::EmptyCollection("states"));
    }
    if problem.states.len() > MAX_STATES {
        return Err(CouplingError::TooMany {
            field: "states",
            count: problem.states.len(),
            maximum: MAX_STATES,
        });
    }
    if problem.sources.is_empty() {
        return Err(CouplingError::EmptyCollection("sources"));
    }
    if problem.sources.len() > MAX_SOURCES {
        return Err(CouplingError::TooMany {
            field: "sources",
            count: problem.sources.len(),
            maximum: MAX_SOURCES,
        });
    }
    if problem.action_ids.is_empty() {
        return Err(CouplingError::EmptyCollection("actions"));
    }
    if problem.action_ids.len() > MAX_ACTIONS {
        return Err(CouplingError::TooMany {
            field: "actions",
            count: problem.action_ids.len(),
            maximum: MAX_ACTIONS,
        });
    }

    let mut state_ids = BTreeSet::new();
    let mut prior_sum = 0.0;
    for state in &problem.states {
        valid_id(&state.state_id, "state")?;
        if !state_ids.insert(state.state_id.as_str()) {
            return Err(CouplingError::DuplicateIdentifier {
                field: "state",
                id: state.state_id.clone(),
            });
        }
        if !state.probability.is_finite() || !(0.0..=1.0).contains(&state.probability) {
            return Err(CouplingError::InvalidProbability {
                field: format!("prior.{}", state.state_id),
                value: state.probability,
            });
        }
        prior_sum += state.probability;
    }
    if !prior_sum.is_finite() || (prior_sum - 1.0).abs() > TOLERANCE {
        return Err(CouplingError::InvalidProbability {
            field: "prior mass must sum to one".into(),
            value: prior_sum,
        });
    }

    let mut action_ids = BTreeSet::new();
    for action_id in &problem.action_ids {
        valid_id(action_id, "action")?;
        if !action_ids.insert(action_id.as_str()) {
            return Err(CouplingError::DuplicateIdentifier {
                field: "action",
                id: action_id.clone(),
            });
        }
        let losses = problem.loss_by_action_state.get(action_id).ok_or_else(|| {
            CouplingError::MissingLoss {
                action_id: action_id.clone(),
                state_id: problem.states[0].state_id.clone(),
            }
        })?;
        for state in &problem.states {
            let loss =
                losses
                    .get(&state.state_id)
                    .copied()
                    .ok_or_else(|| CouplingError::MissingLoss {
                        action_id: action_id.clone(),
                        state_id: state.state_id.clone(),
                    })?;
            if !loss.is_finite() || !(0.0..=1.0).contains(&loss) {
                return Err(CouplingError::InvalidLoss {
                    action_id: action_id.clone(),
                    state_id: state.state_id.clone(),
                    value: loss,
                });
            }
        }
    }

    let mut source_ids = BTreeSet::new();
    let mut radices = Vec::with_capacity(problem.sources.len());
    for source in &problem.sources {
        valid_id(&source.source_id, "source")?;
        if !source_ids.insert(source.source_id.as_str()) {
            return Err(CouplingError::DuplicateIdentifier {
                field: "source",
                id: source.source_id.clone(),
            });
        }
        if source.outcomes.is_empty() {
            return Err(CouplingError::EmptyCollection("source outcomes"));
        }
        if source.outcomes.len() > MAX_OUTCOMES_PER_SOURCE {
            return Err(CouplingError::TooMany {
                field: "outcomes per source",
                count: source.outcomes.len(),
                maximum: MAX_OUTCOMES_PER_SOURCE,
            });
        }
        let mut outcome_ids = BTreeSet::new();
        for outcome in &source.outcomes {
            valid_id(&outcome.outcome_id, "outcome")?;
            if !outcome_ids.insert(outcome.outcome_id.as_str()) {
                return Err(CouplingError::DuplicateIdentifier {
                    field: "outcome",
                    id: outcome.outcome_id.clone(),
                });
            }
            for state_key in outcome.probability_by_state.keys() {
                if !state_ids.contains(state_key.as_str()) {
                    return Err(CouplingError::UnknownState {
                        field: "marginal probability",
                        id: state_key.clone(),
                    });
                }
            }
        }
        for state in &problem.states {
            let mut mass = 0.0;
            for outcome in &source.outcomes {
                let probability = outcome
                    .probability_by_state
                    .get(&state.state_id)
                    .copied()
                    .ok_or_else(|| CouplingError::MissingStateProbability {
                        source_id: source.source_id.clone(),
                        outcome_id: outcome.outcome_id.clone(),
                        state_id: state.state_id.clone(),
                    })?;
                if !probability.is_finite() || !(0.0..=1.0).contains(&probability) {
                    return Err(CouplingError::InvalidProbability {
                        field: format!(
                            "{}.{}.{}",
                            source.source_id, outcome.outcome_id, state.state_id
                        ),
                        value: probability,
                    });
                }
                mass += probability;
            }
            if !mass.is_finite() || (mass - 1.0).abs() > TOLERANCE {
                return Err(CouplingError::ProbabilityMassNotNormalized {
                    source_id: source.source_id.clone(),
                    state_id: state.state_id.clone(),
                    sum: mass,
                });
            }
        }
        radices.push(source.outcomes.len());
    }

    let cells = checked_product(&radices).ok_or(CouplingError::JointSpaceTooLarge {
        cells: usize::MAX,
        maximum: MAX_JOINT_CELLS,
    })?;
    if cells > MAX_JOINT_CELLS {
        return Err(CouplingError::JointSpaceTooLarge {
            cells,
            maximum: MAX_JOINT_CELLS,
        });
    }

    let mut profiles = Vec::with_capacity(cells);
    enumerate_profiles(&radices, 0, &mut Vec::new(), &mut profiles);
    Ok(Layout { profiles, radices })
}

fn validate_policy(
    problem: &CouplingProblem,
    layout: &Layout,
    policy: &DeterministicPolicy,
) -> Result<(), CouplingError> {
    valid_id(&policy.policy_id, "policy")?;
    if policy.action_by_joint_profile.len() != layout.profiles.len() {
        return Err(CouplingError::PolicyLengthMismatch {
            expected: layout.profiles.len(),
            actual: policy.action_by_joint_profile.len(),
        });
    }
    let actions: BTreeSet<&str> = problem.action_ids.iter().map(String::as_str).collect();
    for action in &policy.action_by_joint_profile {
        if !actions.contains(action.as_str()) {
            return Err(CouplingError::UnknownPolicyAction(action.clone()));
        }
    }
    Ok(())
}

/// A two-phase simplex solver for max c·x subject to A·x <= b and x >= 0.
/// It is intentionally private and used only for small, bounded benchmark LPs.
struct Simplex {
    m: usize,
    n: usize,
    basis: Vec<isize>,
    nonbasis: Vec<isize>,
    tableau: Vec<Vec<f64>>,
    pivots: usize,
}

impl Simplex {
    fn new(a: &[Vec<f64>], b: &[f64], c: &[f64]) -> Self {
        let m = b.len();
        let n = c.len();
        let mut tableau = vec![vec![0.0; n + 2]; m + 2];
        let mut basis = vec![0isize; m];
        let mut nonbasis = vec![0isize; n + 1];

        for i in 0..m {
            for j in 0..n {
                tableau[i][j] = a[i][j];
            }
            basis[i] = (n + i) as isize;
            tableau[i][n] = -1.0;
            tableau[i][n + 1] = b[i];
        }
        for j in 0..n {
            nonbasis[j] = j as isize;
            tableau[m][j] = -c[j];
        }
        nonbasis[n] = -1;
        tableau[m + 1][n] = 1.0;

        Self {
            m,
            n,
            basis,
            nonbasis,
            tableau,
            pivots: 0,
        }
    }

    fn pivot(&mut self, row: usize, column: usize) {
        let inverse = 1.0 / self.tableau[row][column];
        let pivot_row = self.tableau[row].clone();

        for i in 0..(self.m + 2) {
            if i == row {
                continue;
            }
            let factor = self.tableau[i][column] * inverse;
            for (j, pivot_value) in pivot_row.iter().enumerate() {
                if j != column {
                    self.tableau[i][j] -= pivot_value * factor;
                }
            }
        }
        for (j, pivot_value) in pivot_row.iter().enumerate() {
            if j != column {
                self.tableau[row][j] = pivot_value * inverse;
            }
        }
        for i in 0..(self.m + 2) {
            if i != row {
                self.tableau[i][column] *= -inverse;
            }
        }
        self.tableau[row][column] = inverse;
        std::mem::swap(&mut self.basis[row], &mut self.nonbasis[column]);
        self.pivots += 1;
    }

    fn simplex(&mut self, phase: usize) -> Result<bool, CouplingError> {
        let objective_row = if phase == 1 { self.m + 1 } else { self.m };
        loop {
            if self.pivots >= MAX_SIMPLEX_PIVOTS {
                return Err(CouplingError::SimplexIterationLimit);
            }
            let mut entering: Option<usize> = None;
            for column in 0..=self.n {
                if phase == 2 && self.nonbasis[column] == -1 {
                    continue;
                }
                match entering {
                    None => entering = Some(column),
                    Some(current) => {
                        let delta = self.tableau[objective_row][column]
                            - self.tableau[objective_row][current];
                        if delta < -TOLERANCE
                            || (delta.abs() <= TOLERANCE
                                && self.nonbasis[column] < self.nonbasis[current])
                        {
                            entering = Some(column);
                        }
                    }
                }
            }
            let column = entering.ok_or(CouplingError::NumericalFailure(
                "simplex has no entering column",
            ))?;
            if self.tableau[objective_row][column] >= -TOLERANCE {
                return Ok(true);
            }

            let mut leaving: Option<usize> = None;
            for row in 0..self.m {
                if self.tableau[row][column] <= TOLERANCE {
                    continue;
                }
                match leaving {
                    None => leaving = Some(row),
                    Some(current) => {
                        let lhs = self.tableau[row][self.n + 1] / self.tableau[row][column];
                        let rhs = self.tableau[current][self.n + 1] / self.tableau[current][column];
                        if lhs < rhs - TOLERANCE
                            || ((lhs - rhs).abs() <= TOLERANCE
                                && self.basis[row] < self.basis[current])
                        {
                            leaving = Some(row);
                        }
                    }
                }
            }
            let Some(row) = leaving else {
                return Ok(false);
            };
            self.pivot(row, column);
        }
    }

    fn solve(mut self) -> Result<(Vec<f64>, f64, usize), CouplingError> {
        let mut most_negative = 0usize;
        for row in 1..self.m {
            if self.tableau[row][self.n + 1] < self.tableau[most_negative][self.n + 1] {
                most_negative = row;
            }
        }

        if self.tableau[most_negative][self.n + 1] < -TOLERANCE {
            self.pivot(most_negative, self.n);
            if !self.simplex(1)? || self.tableau[self.m + 1][self.n + 1] < -TOLERANCE {
                return Err(CouplingError::InfeasibleCoupling);
            }
            if self.tableau[self.m + 1][self.n + 1].abs() > WITNESS_TOLERANCE {
                return Err(CouplingError::InfeasibleCoupling);
            }
            if let Some(row) = self.basis.iter().position(|variable| *variable == -1) {
                let mut column: Option<usize> = None;
                for candidate in 0..=self.n {
                    if self.tableau[row][candidate].abs() <= TOLERANCE {
                        continue;
                    }
                    match column {
                        None => column = Some(candidate),
                        Some(current) => {
                            let delta = self.tableau[row][candidate] - self.tableau[row][current];
                            if delta < -TOLERANCE
                                || (delta.abs() <= TOLERANCE
                                    && self.nonbasis[candidate] < self.nonbasis[current])
                            {
                                column = Some(candidate);
                            }
                        }
                    }
                }
                if let Some(column) = column {
                    self.pivot(row, column);
                }
            }
        }

        if !self.simplex(2)? {
            return Err(CouplingError::UnboundedCoupling);
        }

        let mut solution = vec![0.0; self.n];
        for row in 0..self.m {
            let variable = self.basis[row];
            if variable >= 0 && (variable as usize) < self.n {
                solution[variable as usize] = self.tableau[row][self.n + 1];
            }
        }
        let objective = self.tableau[self.m][self.n + 1];
        if !objective.is_finite() || solution.iter().any(|value| !value.is_finite()) {
            return Err(CouplingError::NumericalFailure("non-finite simplex result"));
        }
        Ok((solution, objective, self.pivots))
    }
}

fn state_source_probability(source: &SourceMarginal, outcome_index: usize, state_id: &str) -> f64 {
    source.outcomes[outcome_index].probability_by_state[state_id]
}

fn solve_state_coupling(
    problem: &CouplingProblem,
    layout: &Layout,
    policy: &DeterministicPolicy,
    state_id: &str,
) -> Result<StateCouplingWitness, CouplingError> {
    let cell_count = layout.profiles.len();
    let mut equality_rows: Vec<Vec<f64>> = Vec::new();
    let mut equality_rhs: Vec<f64> = Vec::new();

    // Normalization plus all but one outcome marginal for each source.
    // The omitted outcome follows from normalization and the other marginals.
    equality_rows.push(vec![1.0; cell_count]);
    equality_rhs.push(1.0);
    for (source_index, source) in problem.sources.iter().enumerate() {
        for outcome_index in 0..(source.outcomes.len() - 1) {
            let row = layout
                .profiles
                .iter()
                .map(|profile| {
                    if profile[source_index] == outcome_index {
                        1.0
                    } else {
                        0.0
                    }
                })
                .collect();
            equality_rows.push(row);
            equality_rhs.push(state_source_probability(source, outcome_index, state_id));
        }
    }

    let mut a = Vec::with_capacity(equality_rows.len() * 2);
    let mut b = Vec::with_capacity(equality_rows.len() * 2);
    for (row, rhs) in equality_rows.iter().zip(equality_rhs.iter()) {
        a.push(row.clone());
        b.push(*rhs);
        a.push(row.iter().map(|value| -*value).collect());
        b.push(-*rhs);
    }

    let objective: Vec<f64> = layout
        .profiles
        .iter()
        .map(|profile| {
            let action_id = &policy.action_by_joint_profile[profile_index(layout, profile)];
            problem.loss_by_action_state[action_id][state_id]
        })
        .collect();

    let (mut joint_probabilities, simplex_objective, pivots) =
        Simplex::new(&a, &b, &objective).solve()?;
    for probability in &mut joint_probabilities {
        if *probability < 0.0 && *probability >= -WITNESS_TOLERANCE {
            *probability = 0.0;
        }
        if *probability < 0.0 || !probability.is_finite() {
            return Err(CouplingError::NumericalFailure(
                "invalid joint probability witness",
            ));
        }
    }

    for (row, rhs) in equality_rows.iter().zip(equality_rhs.iter()) {
        let observed: f64 = row
            .iter()
            .zip(joint_probabilities.iter())
            .map(|(coefficient, probability)| coefficient * probability)
            .sum();
        if (observed - rhs).abs() > WITNESS_TOLERANCE {
            return Err(CouplingError::NumericalFailure(
                "simplex witness violates a marginal constraint",
            ));
        }
    }

    let worst_case_expected_loss: f64 = joint_probabilities
        .iter()
        .zip(objective.iter())
        .map(|(p, loss)| p * loss)
        .sum();
    if !worst_case_expected_loss.is_finite()
        || (worst_case_expected_loss - simplex_objective).abs() > WITNESS_TOLERANCE
        || !(-WITNESS_TOLERANCE..=1.0 + WITNESS_TOLERANCE).contains(&worst_case_expected_loss)
    {
        return Err(CouplingError::NumericalFailure(
            "simplex objective and coupling witness disagree",
        ));
    }

    Ok(StateCouplingWitness {
        state_id: state_id.to_owned(),
        worst_case_expected_loss: worst_case_expected_loss.clamp(0.0, 1.0),
        joint_probabilities,
        simplex_pivots: pivots,
    })
}

const MAX_BETA_CF_ITERATIONS: usize = 10_000;
const MAX_BETA_QUANTILE_ITERATIONS: usize = 256;
const BETA_CF_EPSILON: f64 = 3.0e-14;
const BETA_CF_FPMIN: f64 = 1.0e-300;

fn log_gamma_positive(z: f64) -> Result<f64, CouplingError> {
    const COEFFICIENTS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if !z.is_finite() || z <= 0.0 {
        return Err(CouplingError::NumericalFailure(
            "log-gamma requires a positive finite argument",
        ));
    }
    let shifted = z - 1.0;
    let mut series = COEFFICIENTS[0];
    for (index, coefficient) in COEFFICIENTS.iter().enumerate().skip(1) {
        series += coefficient / (shifted + index as f64);
    }
    let t = shifted + 7.5;
    let result = 0.918_938_533_204_672_7 + (shifted + 0.5) * t.ln() - t + series.ln();
    if result.is_finite() {
        Ok(result)
    } else {
        Err(CouplingError::NumericalFailure(
            "log-gamma produced a non-finite result",
        ))
    }
}

fn beta_continued_fraction(a: f64, b: f64, x: f64) -> Result<f64, CouplingError> {
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - (qab * x / qap);
    if d.abs() < BETA_CF_FPMIN {
        d = BETA_CF_FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..=MAX_BETA_CF_ITERATIONS {
        let m_value = m as f64;
        let m2 = 2.0 * m_value;
        let mut aa = m_value * (b - m_value) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < BETA_CF_FPMIN {
            d = BETA_CF_FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < BETA_CF_FPMIN {
            c = BETA_CF_FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        aa = -(a + m_value) * (qab + m_value) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < BETA_CF_FPMIN {
            d = BETA_CF_FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < BETA_CF_FPMIN {
            c = BETA_CF_FPMIN;
        }
        d = 1.0 / d;
        let delta = d * c;
        h *= delta;
        if (delta - 1.0).abs() <= BETA_CF_EPSILON && h.is_finite() {
            return Ok(h);
        }
    }
    Err(CouplingError::NumericalFailure(
        "incomplete-beta continued fraction did not converge",
    ))
}

fn regularized_incomplete_beta(x: f64, a: f64, b: f64) -> Result<f64, CouplingError> {
    if !a.is_finite() || !b.is_finite() || a <= 0.0 || b <= 0.0 {
        return Err(CouplingError::NumericalFailure(
            "incomplete beta requires positive finite shape parameters",
        ));
    }
    if !x.is_finite() || !(0.0..=1.0).contains(&x) {
        return Err(CouplingError::NumericalFailure(
            "incomplete beta argument must be in [0, 1]",
        ));
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    if x == 1.0 {
        return Ok(1.0);
    }

    let log_beta_density =
        log_gamma_positive(a + b)? - log_gamma_positive(a)? - log_gamma_positive(b)?
            + a * x.ln()
            + b * (-x).ln_1p();
    let beta_factor = log_beta_density.exp();
    let result = if x < (a + 1.0) / (a + b + 2.0) {
        beta_factor * beta_continued_fraction(a, b, x)? / a
    } else {
        1.0 - beta_factor * beta_continued_fraction(b, a, 1.0 - x)? / b
    };
    if !result.is_finite() {
        return Err(CouplingError::NumericalFailure(
            "regularized incomplete beta produced a non-finite result",
        ));
    }
    Ok(result.clamp(0.0, 1.0))
}

fn beta_quantile(probability: f64, a: f64, b: f64) -> Result<f64, CouplingError> {
    if !probability.is_finite() || !(0.0..=1.0).contains(&probability) {
        return Err(CouplingError::NumericalFailure(
            "beta quantile probability must be in [0, 1]",
        ));
    }
    if probability == 0.0 {
        return Ok(0.0);
    }
    if probability == 1.0 {
        return Ok(1.0);
    }
    // Reflect upper-tail requests to keep the root search away from CDF values
    // that round to one.
    if probability > 0.5 {
        return Ok(1.0 - beta_quantile(1.0 - probability, b, a)?);
    }

    let mut lower = 0.0;
    let mut upper = 1.0;
    for _ in 0..MAX_BETA_QUANTILE_ITERATIONS {
        let midpoint = lower + (upper - lower) * 0.5;
        let cdf = regularized_incomplete_beta(midpoint, a, b)?;
        if cdf < probability {
            lower = midpoint;
        } else {
            upper = midpoint;
        }
        if upper - lower <= 4.0 * f64::EPSILON * midpoint.abs().max(1.0e-300) {
            break;
        }
    }
    let quantile = lower + (upper - lower) * 0.5;
    if quantile.is_finite() {
        Ok(quantile.clamp(0.0, 1.0))
    } else {
        Err(CouplingError::NumericalFailure(
            "beta quantile produced a non-finite result",
        ))
    }
}

/// Equal-tailed Clopper-Pearson exact binomial interval at the supplied
/// two-sided per-cell error probability.
fn clopper_pearson_interval(
    successes: usize,
    trials: usize,
    cell_alpha: f64,
) -> Result<ProbabilityInterval, CouplingError> {
    if trials == 0 || successes > trials {
        return Err(CouplingError::InvalidCalibrationReceipt(
            "Clopper-Pearson counts require 0 <= successes <= positive trials",
        ));
    }
    if !cell_alpha.is_finite() || !(0.0..1.0).contains(&cell_alpha) {
        return Err(CouplingError::InvalidCalibrationCoverage(1.0 - cell_alpha));
    }
    // usize values above 2^53 cannot be represented as consecutive integers
    // in f64, which would invalidate the beta shape parameters.
    if (trials as u128) > (1u128 << 53) {
        return Err(CouplingError::InvalidCalibrationReceipt(
            "Clopper-Pearson trial count exceeds exact f64 integer range",
        ));
    }

    let n = trials as f64;
    let k = successes as f64;
    let tail_probability = cell_alpha * 0.5;
    let lower = if successes == 0 {
        0.0
    } else {
        beta_quantile(tail_probability, k, n - k + 1.0)?
    };
    let upper = if successes == trials {
        1.0
    } else {
        beta_quantile(1.0 - tail_probability, k + 1.0, n - k)?
    };
    if !lower.is_finite() || !upper.is_finite() || lower < 0.0 || upper > 1.0 || lower > upper {
        return Err(CouplingError::NumericalFailure(
            "invalid Clopper-Pearson interval endpoints",
        ));
    }
    Ok(ProbabilityInterval { lower, upper })
}

fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn validate_calibration_receipt(
    receipt: &MarginalCalibrationReceipt,
    problem: &BoundedCouplingProblem,
) -> Result<(), CouplingError> {
    valid_id(&receipt.calibration_id, "calibration")?;
    valid_id(&receipt.method_id, "calibration method")?;
    valid_id(&receipt.sampling_assumption_id, "sampling assumption")?;
    valid_id(&receipt.multiplicity_method_id, "multiplicity method")?;
    if !receipt.nominal_simultaneous_coverage.is_finite()
        || !(0.0..1.0).contains(&receipt.nominal_simultaneous_coverage)
    {
        return Err(CouplingError::InvalidCalibrationCoverage(
            receipt.nominal_simultaneous_coverage,
        ));
    }
    if !is_sha256_hex(&receipt.dataset_sha256) {
        return Err(CouplingError::InvalidCalibrationReceipt(
            "dataset digest must be 64 hexadecimal characters",
        ));
    }
    if !is_sha256_hex(&receipt.simultaneous_scope_sha256) {
        return Err(CouplingError::InvalidCalibrationReceipt(
            "simultaneous scope digest must be 64 hexadecimal characters",
        ));
    }

    let expected_strata = problem
        .sources
        .len()
        .checked_mul(problem.states.len())
        .ok_or(CouplingError::InvalidCalibrationReceipt(
            "calibration stratum count overflow",
        ))?;
    if receipt.strata.len() != expected_strata {
        return Err(CouplingError::InvalidCalibrationReceipt(
            "calibration receipt must contain exactly one stratum per source and state",
        ));
    }

    let known_sources: BTreeSet<&str> = problem
        .sources
        .iter()
        .map(|source| source.source_id.as_str())
        .collect();
    let known_states: BTreeSet<&str> = problem
        .states
        .iter()
        .map(|state| state.state_id.as_str())
        .collect();
    let mut seen = BTreeSet::new();
    for stratum in &receipt.strata {
        valid_id(&stratum.source_id, "calibration source")?;
        valid_id(&stratum.state_id, "calibration state")?;
        valid_id(&stratum.sampling_unit_id, "sampling unit")?;
        if stratum.sample_size == 0 {
            return Err(CouplingError::InvalidCalibrationReceipt(
                "every calibration stratum must have a positive sample size",
            ));
        }
        if !known_sources.contains(stratum.source_id.as_str())
            || !known_states.contains(stratum.state_id.as_str())
        {
            return Err(CouplingError::InvalidCalibrationReceipt(
                "calibration stratum references an unknown source or state",
            ));
        }
        if !seen.insert((stratum.source_id.as_str(), stratum.state_id.as_str())) {
            return Err(CouplingError::InvalidCalibrationReceipt(
                "duplicate source/state calibration stratum",
            ));
        }
    }
    Ok(())
}

/// Construct one feasible representative marginal distribution per source and
/// state. This is used only to reuse the point-problem structural validation
/// and canonical profile layout; the interval LP below still optimizes over
/// the full interval ambiguity set.
fn validate_bounded_problem(
    problem: &BoundedCouplingProblem,
) -> Result<(CouplingProblem, Layout), CouplingError> {
    validate_calibration_receipt(&problem.calibration, problem)?;

    let known_states: BTreeSet<&str> = problem
        .states
        .iter()
        .map(|state| state.state_id.as_str())
        .collect();
    let mut representative_sources = Vec::with_capacity(problem.sources.len());

    for source in &problem.sources {
        let mut representative_by_outcome: Vec<BTreeMap<String, f64>> =
            source.outcomes.iter().map(|_| BTreeMap::new()).collect();

        for outcome in &source.outcomes {
            for state_id in outcome.bounds_by_state.keys() {
                if !known_states.contains(state_id.as_str()) {
                    return Err(CouplingError::UnknownState {
                        field: "marginal interval",
                        id: state_id.clone(),
                    });
                }
            }
        }

        for state in &problem.states {
            let mut lower_sum = 0.0;
            let mut upper_sum = 0.0;
            let mut intervals = Vec::with_capacity(source.outcomes.len());
            for outcome in &source.outcomes {
                let interval = outcome
                    .bounds_by_state
                    .get(&state.state_id)
                    .copied()
                    .ok_or_else(|| CouplingError::MissingStateProbability {
                        source_id: source.source_id.clone(),
                        outcome_id: outcome.outcome_id.clone(),
                        state_id: state.state_id.clone(),
                    })?;
                if !interval.lower.is_finite()
                    || !interval.upper.is_finite()
                    || !(0.0..=1.0).contains(&interval.lower)
                    || !(0.0..=1.0).contains(&interval.upper)
                    || interval.lower > interval.upper
                {
                    return Err(CouplingError::InvalidProbabilityInterval {
                        source_id: source.source_id.clone(),
                        outcome_id: outcome.outcome_id.clone(),
                        state_id: state.state_id.clone(),
                        lower: interval.lower,
                        upper: interval.upper,
                    });
                }
                lower_sum += interval.lower;
                upper_sum += interval.upper;
                intervals.push(interval);
            }

            if !lower_sum.is_finite()
                || !upper_sum.is_finite()
                || lower_sum > 1.0 + TOLERANCE
                || upper_sum < 1.0 - TOLERANCE
            {
                return Err(CouplingError::MarginalIntervalsInfeasible {
                    source_id: source.source_id.clone(),
                    state_id: state.state_id.clone(),
                    lower_sum,
                    upper_sum,
                });
            }

            let mut remaining = (1.0 - lower_sum).max(0.0);
            for (outcome_index, interval) in intervals.iter().enumerate() {
                let available = (interval.upper - interval.lower).max(0.0);
                let added = remaining.min(available);
                let probability = interval.lower + added;
                representative_by_outcome[outcome_index]
                    .insert(state.state_id.clone(), probability);
                remaining = (remaining - added).max(0.0);
            }
            if remaining > WITNESS_TOLERANCE {
                return Err(CouplingError::MarginalIntervalsInfeasible {
                    source_id: source.source_id.clone(),
                    state_id: state.state_id.clone(),
                    lower_sum,
                    upper_sum,
                });
            }
        }

        representative_sources.push(SourceMarginal {
            source_id: source.source_id.clone(),
            outcomes: source
                .outcomes
                .iter()
                .zip(representative_by_outcome)
                .map(|(outcome, probability_by_state)| MarginalOutcome {
                    outcome_id: outcome.outcome_id.clone(),
                    probability_by_state,
                })
                .collect(),
        });
    }

    let representative_problem = CouplingProblem {
        states: problem.states.clone(),
        sources: representative_sources,
        action_ids: problem.action_ids.clone(),
        loss_by_action_state: problem.loss_by_action_state.clone(),
    };
    let layout = validate_problem(&representative_problem)?;
    Ok((representative_problem, layout))
}

/// Calculate a common per-stratum sample size sufficient for a requested
/// maximum two-sided Hoeffding half-width, with a Bonferroni union bound over
/// the declared source × state × outcome probability cells.
///
/// This is a planning bound under the same IID sampling-unit assumption as
/// build_hoeffding_bounded_problem.
pub fn required_hoeffding_sample_size(
    probability_cell_count: usize,
    familywise_alpha: f64,
    maximum_half_width: f64,
) -> Result<usize, CouplingError> {
    if probability_cell_count == 0 {
        return Err(CouplingError::EmptyCollection("probability cells"));
    }
    if !familywise_alpha.is_finite() || !(0.0..1.0).contains(&familywise_alpha) {
        return Err(CouplingError::InvalidCalibrationCoverage(
            1.0 - familywise_alpha,
        ));
    }
    if !maximum_half_width.is_finite()
        || !(0.0..=1.0).contains(&maximum_half_width)
        || maximum_half_width == 0.0
    {
        return Err(CouplingError::InvalidCalibrationReceipt(
            "maximum Hoeffding half-width must be in (0, 1]",
        ));
    }
    let log_term = (2.0 * probability_cell_count as f64 / familywise_alpha).ln();
    let required = log_term / (2.0 * maximum_half_width * maximum_half_width);
    if !log_term.is_finite()
        || !required.is_finite()
        || required < 0.0
        || required > usize::MAX as f64
    {
        return Err(CouplingError::NumericalFailure(
            "required Hoeffding sample size is not representable",
        ));
    }
    Ok((required.ceil() as usize).max(1))
}

/// Build simultaneous, finite-sample Hoeffding intervals from multinomial
/// calibration counts.
///
/// For each source × state × outcome cell, the empirical frequency receives a
/// two-sided Hoeffding radius
///
///     epsilon = sqrt(ln(2 K / alpha) / (2 n))
///
/// where K is the total number of probability cells and alpha is the declared
/// familywise error budget. A union bound gives simultaneous coverage at least
/// 1 - alpha, conditional on independent, identically distributed sampling
/// units within each source/state stratum. No independence across cells or
/// strata is required for the union bound.
///
/// The IID assumption is caller-attested and cannot be verified from counts.
/// This is a conservative distribution-free baseline; clustered, temporal,
/// adaptive, or weighted sampling requires a different qualified method.
fn build_simultaneous_bounded_problem(
    states: Vec<StatePrior>,
    source_definitions: Vec<SourceOutcomeDefinition>,
    action_ids: Vec<String>,
    loss_by_action_state: BTreeMap<String, BTreeMap<String, f64>>,
    calibration_strata: Vec<MultinomialCalibrationStratumCounts>,
    config: HoeffdingCalibrationConfig,
    method: SimultaneousMarginalIntervalMethod,
) -> Result<SimultaneousIntervalConstruction, CouplingError> {
    if !config.iid_sampling_assumption_attested {
        return Err(CouplingError::InvalidCalibrationReceipt(
            "IID sampling-unit assumption must be explicitly attested",
        ));
    }
    valid_id(&config.calibration_id, "calibration")?;
    if !is_sha256_hex(&config.dataset_sha256) || !is_sha256_hex(&config.simultaneous_scope_sha256) {
        return Err(CouplingError::InvalidCalibrationReceipt(
            "dataset and simultaneous-scope digests must be SHA-256 hex",
        ));
    }
    if !config.nominal_simultaneous_coverage.is_finite()
        || !(0.0..1.0).contains(&config.nominal_simultaneous_coverage)
    {
        return Err(CouplingError::InvalidCalibrationCoverage(
            config.nominal_simultaneous_coverage,
        ));
    }
    if states.is_empty() || source_definitions.is_empty() {
        return Err(CouplingError::EmptyCollection(
            "states and source definitions are required",
        ));
    }
    if states.len() > MAX_STATES {
        return Err(CouplingError::TooMany {
            field: "states",
            count: states.len(),
            maximum: MAX_STATES,
        });
    }
    if source_definitions.len() > MAX_SOURCES {
        return Err(CouplingError::TooMany {
            field: "sources",
            count: source_definitions.len(),
            maximum: MAX_SOURCES,
        });
    }
    if action_ids.is_empty() || action_ids.len() > MAX_ACTIONS {
        return Err(CouplingError::TooMany {
            field: "actions",
            count: action_ids.len(),
            maximum: MAX_ACTIONS,
        });
    }

    let mut state_ids = BTreeSet::new();
    for state in &states {
        valid_id(&state.state_id, "state")?;
        if !state_ids.insert(state.state_id.as_str()) {
            return Err(CouplingError::DuplicateIdentifier {
                field: "state",
                id: state.state_id.clone(),
            });
        }
    }

    let mut source_ids = BTreeSet::new();
    let mut probability_cell_count = 0usize;
    let mut outcome_ids_by_source = BTreeMap::<String, BTreeSet<String>>::new();
    for source in &source_definitions {
        valid_id(&source.source_id, "source")?;
        if !source_ids.insert(source.source_id.as_str()) {
            return Err(CouplingError::DuplicateIdentifier {
                field: "source",
                id: source.source_id.clone(),
            });
        }
        if source.outcome_ids.is_empty() {
            return Err(CouplingError::EmptyCollection("source outcomes"));
        }
        if source.outcome_ids.len() > MAX_OUTCOMES_PER_SOURCE {
            return Err(CouplingError::TooMany {
                field: "outcomes per source",
                count: source.outcome_ids.len(),
                maximum: MAX_OUTCOMES_PER_SOURCE,
            });
        }
        let mut outcome_ids = BTreeSet::new();
        for outcome_id in &source.outcome_ids {
            valid_id(outcome_id, "outcome")?;
            if !outcome_ids.insert(outcome_id.clone()) {
                return Err(CouplingError::DuplicateIdentifier {
                    field: "outcome",
                    id: outcome_id.clone(),
                });
            }
        }
        let source_cells = source.outcome_ids.len().checked_mul(states.len()).ok_or(
            CouplingError::InvalidCalibrationReceipt("probability-cell count overflow"),
        )?;
        probability_cell_count = probability_cell_count.checked_add(source_cells).ok_or(
            CouplingError::InvalidCalibrationReceipt("probability-cell count overflow"),
        )?;
        outcome_ids_by_source.insert(source.source_id.clone(), outcome_ids);
    }
    if probability_cell_count == 0 {
        return Err(CouplingError::EmptyCollection("probability cells"));
    }

    let expected_strata = source_definitions.len().checked_mul(states.len()).ok_or(
        CouplingError::InvalidCalibrationReceipt("calibration stratum count overflow"),
    )?;
    if calibration_strata.len() != expected_strata {
        return Err(CouplingError::InvalidCalibrationReceipt(
            "exactly one count stratum is required per source × state pair",
        ));
    }

    let alpha = 1.0 - config.nominal_simultaneous_coverage;
    if !alpha.is_finite() || alpha <= 0.0 {
        return Err(CouplingError::InvalidCalibrationCoverage(
            config.nominal_simultaneous_coverage,
        ));
    }
    let log_term = (2.0 * probability_cell_count as f64 / alpha).ln();
    if !log_term.is_finite() || log_term <= 0.0 {
        return Err(CouplingError::NumericalFailure(
            "invalid Hoeffding logarithm",
        ));
    }

    let mut observed_counts =
        BTreeMap::<(String, String), MultinomialCalibrationStratumCounts>::new();
    for stratum in calibration_strata {
        valid_id(&stratum.source_id, "calibration source")?;
        valid_id(&stratum.state_id, "calibration state")?;
        valid_id(&stratum.sampling_unit_id, "sampling unit")?;
        if !source_ids.contains(stratum.source_id.as_str())
            || !state_ids.contains(stratum.state_id.as_str())
        {
            return Err(CouplingError::InvalidCalibrationReceipt(
                "calibration counts reference unknown source or state",
            ));
        }
        if stratum.sample_size == 0 {
            return Err(CouplingError::InvalidCalibrationReceipt(
                "calibration stratum sample size must be positive",
            ));
        }

        let expected_outcomes = outcome_ids_by_source.get(&stratum.source_id).ok_or(
            CouplingError::InvalidCalibrationReceipt("missing source outcome definition"),
        )?;
        let observed_outcomes: BTreeSet<String> =
            stratum.counts_by_outcome.keys().cloned().collect();
        if &observed_outcomes != expected_outcomes {
            return Err(CouplingError::InvalidCalibrationReceipt(
                "counts must contain exactly the declared outcome IDs",
            ));
        }

        let mut count_sum = 0usize;
        for count in stratum.counts_by_outcome.values() {
            count_sum =
                count_sum
                    .checked_add(*count)
                    .ok_or(CouplingError::InvalidCalibrationReceipt(
                        "calibration outcome-count sum overflow",
                    ))?;
        }
        if count_sum != stratum.sample_size {
            return Err(CouplingError::InvalidCalibrationReceipt(
                "outcome counts must sum exactly to stratum sample size",
            ));
        }

        let key = (stratum.source_id.clone(), stratum.state_id.clone());
        if observed_counts.insert(key, stratum).is_some() {
            return Err(CouplingError::InvalidCalibrationReceipt(
                "duplicate source × state calibration count stratum",
            ));
        }
    }

    let mut interval_sources = Vec::with_capacity(source_definitions.len());
    let mut receipt_strata = Vec::with_capacity(expected_strata);
    let mut maximum_half_width = 0.0_f64;

    for source in &source_definitions {
        let mut interval_outcomes = Vec::with_capacity(source.outcome_ids.len());
        for outcome_id in &source.outcome_ids {
            let mut bounds_by_state = BTreeMap::new();
            for state in &states {
                let stratum = observed_counts
                    .get(&(source.source_id.clone(), state.state_id.clone()))
                    .ok_or(CouplingError::InvalidCalibrationReceipt(
                        "missing source × state calibration count stratum",
                    ))?;
                let count = stratum.counts_by_outcome[outcome_id];
                if count > stratum.sample_size {
                    return Err(CouplingError::InvalidCalibrationReceipt(
                        "outcome count exceeds calibration sample size",
                    ));
                }
                let bounds = match method {
                    SimultaneousMarginalIntervalMethod::Hoeffding => {
                        let estimate = count as f64 / stratum.sample_size as f64;
                        let half_width = (log_term / (2.0 * stratum.sample_size as f64)).sqrt();
                        if !estimate.is_finite() || !half_width.is_finite() {
                            return Err(CouplingError::NumericalFailure(
                                "non-finite Hoeffding estimate or radius",
                            ));
                        }
                        ProbabilityInterval {
                            lower: (estimate - half_width).max(0.0),
                            upper: (estimate + half_width).min(1.0),
                        }
                    }
                    SimultaneousMarginalIntervalMethod::ClopperPearson => clopper_pearson_interval(
                        count,
                        stratum.sample_size,
                        alpha / probability_cell_count as f64,
                    )?,
                };
                let half_width = (bounds.upper - bounds.lower) * 0.5;
                maximum_half_width = maximum_half_width.max(half_width);
                bounds_by_state.insert(state.state_id.clone(), bounds);
            }
            interval_outcomes.push(IntervalMarginalOutcome {
                outcome_id: outcome_id.clone(),
                bounds_by_state,
            });
        }
        interval_sources.push(IntervalSourceMarginal {
            source_id: source.source_id.clone(),
            outcomes: interval_outcomes,
        });
    }

    // Preserve the supplied count-stratum sample sizes and sampling-unit
    // declarations in a stable source-major/state-major receipt order.
    for source in &source_definitions {
        for state in &states {
            let stratum = observed_counts
                .get(&(source.source_id.clone(), state.state_id.clone()))
                .ok_or(CouplingError::InvalidCalibrationReceipt(
                    "missing source × state calibration count stratum",
                ))?;
            receipt_strata.push(CalibrationStratum {
                source_id: source.source_id.clone(),
                state_id: state.state_id.clone(),
                sample_size: stratum.sample_size,
                sampling_unit_id: stratum.sampling_unit_id.clone(),
            });
        }
    }

    let bounded_problem = BoundedCouplingProblem {
        states,
        sources: interval_sources,
        action_ids,
        loss_by_action_state,
        calibration: MarginalCalibrationReceipt {
            calibration_id: config.calibration_id,
            method_id: match method {
                SimultaneousMarginalIntervalMethod::Hoeffding => {
                    "hoeffding-simultaneous-marginals-v1"
                }
                SimultaneousMarginalIntervalMethod::ClopperPearson => {
                    "clopper-pearson-bonferroni-simultaneous-marginals-v1"
                }
            }
            .into(),
            dataset_sha256: config.dataset_sha256,
            sampling_assumption_id:
                "iid-independent-sampling-units-within-each-source-state-stratum".into(),
            strata: receipt_strata,
            simultaneous_scope_sha256: config.simultaneous_scope_sha256,
            multiplicity_method_id: "bonferroni-union-bound-over-source-state-outcome-cells-v1"
                .into(),
            nominal_simultaneous_coverage: config.nominal_simultaneous_coverage,
        },
    };
    validate_bounded_problem(&bounded_problem)?;

    Ok(SimultaneousIntervalConstruction {
        problem: bounded_problem,
        probability_cell_count,
        familywise_alpha: alpha,
        maximum_half_width,
        conditional_simultaneous_coverage_lower_bound: 1.0 - alpha,
    })
}

/// Construct two-sided Hoeffding/Bonferroni intervals for all marginal cells.
pub fn build_hoeffding_bounded_problem(
    states: Vec<StatePrior>,
    source_definitions: Vec<SourceOutcomeDefinition>,
    action_ids: Vec<String>,
    loss_by_action_state: BTreeMap<String, BTreeMap<String, f64>>,
    calibration_strata: Vec<MultinomialCalibrationStratumCounts>,
    config: HoeffdingCalibrationConfig,
) -> Result<SimultaneousIntervalConstruction, CouplingError> {
    build_simultaneous_bounded_problem(
        states,
        source_definitions,
        action_ids,
        loss_by_action_state,
        calibration_strata,
        config,
        SimultaneousMarginalIntervalMethod::Hoeffding,
    )
}

/// Construct equal-tailed Clopper-Pearson intervals with a Bonferroni
/// correction over every source × state × outcome marginal cell.
pub fn build_clopper_pearson_bounded_problem(
    states: Vec<StatePrior>,
    source_definitions: Vec<SourceOutcomeDefinition>,
    action_ids: Vec<String>,
    loss_by_action_state: BTreeMap<String, BTreeMap<String, f64>>,
    calibration_strata: Vec<MultinomialCalibrationStratumCounts>,
    config: HoeffdingCalibrationConfig,
) -> Result<SimultaneousIntervalConstruction, CouplingError> {
    build_simultaneous_bounded_problem(
        states,
        source_definitions,
        action_ids,
        loss_by_action_state,
        calibration_strata,
        config,
        SimultaneousMarginalIntervalMethod::ClopperPearson,
    )
}

fn solve_state_bounded_coupling(
    problem: &BoundedCouplingProblem,
    layout: &Layout,
    policy: &DeterministicPolicy,
    state_id: &str,
) -> Result<BoundedStateCouplingWitness, CouplingError> {
    let cell_count = layout.profiles.len();
    let constraint_capacity = 2 + problem
        .sources
        .iter()
        .map(|source| source.outcomes.len() * 2)
        .sum::<usize>();
    let mut a: Vec<Vec<f64>> = Vec::with_capacity(constraint_capacity);
    let mut b: Vec<f64> = Vec::with_capacity(constraint_capacity);

    // The joint distribution must normalize to one.
    a.push(vec![1.0; cell_count]);
    b.push(1.0);
    a.push(vec![-1.0; cell_count]);
    b.push(-1.0);

    // Every source/outcome marginal lies within its declared interval.
    for (source_index, source) in problem.sources.iter().enumerate() {
        for (outcome_index, outcome) in source.outcomes.iter().enumerate() {
            let interval = outcome
                .bounds_by_state
                .get(state_id)
                .copied()
                .ok_or_else(|| CouplingError::MissingStateProbability {
                    source_id: source.source_id.clone(),
                    outcome_id: outcome.outcome_id.clone(),
                    state_id: state_id.to_owned(),
                })?;
            let row: Vec<f64> = layout
                .profiles
                .iter()
                .map(|profile| {
                    if profile[source_index] == outcome_index {
                        1.0
                    } else {
                        0.0
                    }
                })
                .collect();
            a.push(row.clone());
            b.push(interval.upper);
            a.push(row.iter().map(|value| -*value).collect());
            b.push(-interval.lower);
        }
    }

    let objective: Vec<f64> = layout
        .profiles
        .iter()
        .map(|profile| {
            let action_id = &policy.action_by_joint_profile[profile_index(layout, profile)];
            problem.loss_by_action_state[action_id][state_id]
        })
        .collect();

    let (mut joint_probabilities, simplex_objective, pivots) =
        Simplex::new(&a, &b, &objective).solve()?;
    for probability in &mut joint_probabilities {
        if *probability < 0.0 && *probability >= -WITNESS_TOLERANCE {
            *probability = 0.0;
        }
        if *probability < 0.0 || !probability.is_finite() {
            return Err(CouplingError::NumericalFailure(
                "invalid interval-coupling probability witness",
            ));
        }
    }

    let total_probability: f64 = joint_probabilities.iter().sum();
    if (total_probability - 1.0).abs() > WITNESS_TOLERANCE {
        return Err(CouplingError::NumericalFailure(
            "interval-coupling witness does not normalize",
        ));
    }

    let mut marginal_witnesses = Vec::with_capacity(problem.sources.len());
    for (source_index, source) in problem.sources.iter().enumerate() {
        let mut probabilities_by_outcome = Vec::with_capacity(source.outcomes.len());
        for (outcome_index, outcome) in source.outcomes.iter().enumerate() {
            let marginal_probability: f64 = layout
                .profiles
                .iter()
                .zip(joint_probabilities.iter())
                .filter_map(|(profile, probability)| {
                    (profile[source_index] == outcome_index).then_some(*probability)
                })
                .sum();
            let interval = outcome
                .bounds_by_state
                .get(state_id)
                .copied()
                .ok_or_else(|| CouplingError::MissingStateProbability {
                    source_id: source.source_id.clone(),
                    outcome_id: outcome.outcome_id.clone(),
                    state_id: state_id.to_owned(),
                })?;
            if marginal_probability < interval.lower - WITNESS_TOLERANCE
                || marginal_probability > interval.upper + WITNESS_TOLERANCE
            {
                return Err(CouplingError::NumericalFailure(
                    "interval-coupling witness violates a marginal bound",
                ));
            }
            probabilities_by_outcome.push(marginal_probability);
        }
        marginal_witnesses.push(BoundedMarginalWitness {
            source_id: source.source_id.clone(),
            probabilities_by_outcome,
        });
    }

    let worst_case_expected_loss: f64 = joint_probabilities
        .iter()
        .zip(objective.iter())
        .map(|(probability, loss)| probability * loss)
        .sum();
    if !worst_case_expected_loss.is_finite()
        || (worst_case_expected_loss - simplex_objective).abs() > WITNESS_TOLERANCE
        || !(-WITNESS_TOLERANCE..=1.0 + WITNESS_TOLERANCE).contains(&worst_case_expected_loss)
    {
        return Err(CouplingError::NumericalFailure(
            "interval-coupling objective and witness disagree",
        ));
    }

    Ok(BoundedStateCouplingWitness {
        state_id: state_id.to_owned(),
        worst_case_expected_loss: worst_case_expected_loss.clamp(0.0, 1.0),
        joint_probabilities,
        marginal_witnesses,
        simplex_pivots: pivots,
    })
}

/// Evaluate a fixed policy over all joint couplings whose state-conditional
/// source marginals lie in the supplied intervals. The calibration receipt is
/// carried through but its statistical coverage is not independently certified.
pub fn evaluate_policy_robust_with_marginal_intervals(
    problem: &BoundedCouplingProblem,
    policy: &DeterministicPolicy,
) -> Result<BoundedRobustPolicyEvaluation, CouplingError> {
    let (representative_problem, layout) = validate_bounded_problem(problem)?;
    validate_policy(&representative_problem, &layout, policy)?;

    let mut state_witnesses = Vec::with_capacity(problem.states.len());
    let mut worst_case_expected_loss = 0.0;
    for state in &problem.states {
        let witness = solve_state_bounded_coupling(problem, &layout, policy, &state.state_id)?;
        worst_case_expected_loss += state.probability * witness.worst_case_expected_loss;
        state_witnesses.push(witness);
    }
    if !worst_case_expected_loss.is_finite() {
        return Err(CouplingError::NumericalFailure(
            "non-finite interval-bounded aggregate loss",
        ));
    }
    Ok(BoundedRobustPolicyEvaluation {
        policy_id: policy.policy_id.clone(),
        worst_case_expected_loss: worst_case_expected_loss.clamp(0.0, 1.0),
        calibration: problem.calibration.clone(),
        source_marginal_bounds: problem.sources.clone(),
        state_witnesses,
    })
}

/// Exhaustively optimize deterministic policies under interval-bounded source
/// marginals. The exact search is limited to the same small policy space as
/// the point-marginal oracle and rejects oversized searches before enumeration.
pub fn optimize_bounded_deterministic_policy(
    problem: &BoundedCouplingProblem,
) -> Result<BoundedOptimalPolicyResult, CouplingError> {
    let (_, layout) = validate_bounded_problem(problem)?;
    let policy_count = checked_pow(
        problem.action_ids.len() as u64,
        layout.profiles.len() as u32,
    )
    .ok_or(CouplingError::PolicySpaceTooLarge {
        policies: u64::MAX,
        maximum: MAX_POLICY_ENUMERATION,
    })?;
    if policy_count > MAX_POLICY_ENUMERATION {
        return Err(CouplingError::PolicySpaceTooLarge {
            policies: policy_count,
            maximum: MAX_POLICY_ENUMERATION,
        });
    }

    let mut best: Option<(DeterministicPolicy, BoundedRobustPolicyEvaluation)> = None;
    for encoded in 0..policy_count {
        let mut digits = encoded;
        let mut actions = Vec::with_capacity(layout.profiles.len());
        for _ in 0..layout.profiles.len() {
            let action_index = (digits % problem.action_ids.len() as u64) as usize;
            digits /= problem.action_ids.len() as u64;
            actions.push(problem.action_ids[action_index].clone());
        }
        let policy = DeterministicPolicy {
            policy_id: format!("interval-enumerated-{encoded}"),
            action_by_joint_profile: actions,
        };
        let evaluation = evaluate_policy_robust_with_marginal_intervals(problem, &policy)?;
        let replace = match &best {
            None => true,
            Some((current_policy, current_evaluation)) => {
                evaluation.worst_case_expected_loss
                    < current_evaluation.worst_case_expected_loss - TOLERANCE
                    || ((evaluation.worst_case_expected_loss
                        - current_evaluation.worst_case_expected_loss)
                        .abs()
                        <= TOLERANCE
                        && policy.action_by_joint_profile < current_policy.action_by_joint_profile)
            }
        };
        if replace {
            best = Some((policy, evaluation));
        }
    }

    let (policy, evaluation) =
        best.ok_or(CouplingError::EmptyCollection("interval-bounded policies"))?;
    Ok(BoundedOptimalPolicyResult {
        policy,
        evaluation,
        policies_evaluated: policy_count,
    })
}

fn profile_index(layout: &Layout, profile: &[usize]) -> usize {
    let mut index = 0usize;
    for (coordinate, radix) in profile.iter().zip(layout.radices.iter()) {
        index = index * radix + coordinate;
    }
    index
}

/// Evaluate a fixed deterministic policy against all couplings that satisfy
/// every declared state-conditional source marginal.
pub fn evaluate_policy_robust(
    problem: &CouplingProblem,
    policy: &DeterministicPolicy,
) -> Result<RobustPolicyEvaluation, CouplingError> {
    let layout = validate_problem(problem)?;
    validate_policy(problem, &layout, policy)?;

    let mut state_witnesses = Vec::with_capacity(problem.states.len());
    let mut worst_case_expected_loss = 0.0;
    for state in &problem.states {
        let witness = solve_state_coupling(problem, &layout, policy, &state.state_id)?;
        worst_case_expected_loss += state.probability * witness.worst_case_expected_loss;
        state_witnesses.push(witness);
    }
    if !worst_case_expected_loss.is_finite() {
        return Err(CouplingError::NumericalFailure(
            "non-finite aggregate robust loss",
        ));
    }
    Ok(RobustPolicyEvaluation {
        policy_id: policy.policy_id.clone(),
        worst_case_expected_loss: worst_case_expected_loss.clamp(0.0, 1.0),
        state_witnesses,
    })
}

/// Exhaustively optimize deterministic policies for small finite problems.
/// The cap is checked before enumeration; this is an exact small-instance
/// oracle, not an unbounded policy search.
pub fn optimize_deterministic_policy(
    problem: &CouplingProblem,
) -> Result<OptimalPolicyResult, CouplingError> {
    let layout = validate_problem(problem)?;
    let policy_count = checked_pow(
        problem.action_ids.len() as u64,
        layout.profiles.len() as u32,
    )
    .ok_or(CouplingError::PolicySpaceTooLarge {
        policies: u64::MAX,
        maximum: MAX_POLICY_ENUMERATION,
    })?;
    if policy_count > MAX_POLICY_ENUMERATION {
        return Err(CouplingError::PolicySpaceTooLarge {
            policies: policy_count,
            maximum: MAX_POLICY_ENUMERATION,
        });
    }

    let mut best: Option<(DeterministicPolicy, RobustPolicyEvaluation)> = None;
    for encoded in 0..policy_count {
        let mut digits = encoded;
        let mut actions = Vec::with_capacity(layout.profiles.len());
        for _ in 0..layout.profiles.len() {
            let action_index = (digits % problem.action_ids.len() as u64) as usize;
            digits /= problem.action_ids.len() as u64;
            actions.push(problem.action_ids[action_index].clone());
        }
        let policy = DeterministicPolicy {
            policy_id: format!("enumerated-{encoded}"),
            action_by_joint_profile: actions,
        };
        let evaluation = evaluate_policy_robust(problem, &policy)?;
        let replace = match &best {
            None => true,
            Some((current_policy, current_evaluation)) => {
                evaluation.worst_case_expected_loss
                    < current_evaluation.worst_case_expected_loss - TOLERANCE
                    || ((evaluation.worst_case_expected_loss
                        - current_evaluation.worst_case_expected_loss)
                        .abs()
                        <= TOLERANCE
                        && policy.action_by_joint_profile < current_policy.action_by_joint_profile)
            }
        };
        if replace {
            best = Some((policy, evaluation));
        }
    }
    let (policy, evaluation) =
        best.ok_or(CouplingError::EmptyCollection("deterministic policies"))?;
    Ok(OptimalPolicyResult {
        policy,
        evaluation,
        policies_evaluated: policy_count,
    })
}

fn checked_pow(base: u64, exponent: u32) -> Option<u64> {
    let mut result = 1u64;
    for _ in 0..exponent {
        result = result.checked_mul(base)?;
    }
    Some(result)
}

/// Find the strongest policy that observes only one source. The resulting
/// policy is still evaluated against the unrestricted coupling set; because
/// it ignores other sources, its value is invariant to their dependence.
pub fn best_single_source_policy(
    problem: &CouplingProblem,
) -> Result<BestSingleSourceResult, CouplingError> {
    let layout = validate_problem(problem)?;
    let mut best: Option<BestSingleSourceResult> = None;
    let mut total_policies_evaluated = 0u64;

    for (source_index, source) in problem.sources.iter().enumerate() {
        let count = checked_pow(
            problem.action_ids.len() as u64,
            source.outcomes.len() as u32,
        )
        .ok_or(CouplingError::PolicySpaceTooLarge {
            policies: u64::MAX,
            maximum: MAX_POLICY_ENUMERATION,
        })?;
        if count > MAX_POLICY_ENUMERATION {
            return Err(CouplingError::PolicySpaceTooLarge {
                policies: count,
                maximum: MAX_POLICY_ENUMERATION,
            });
        }
        total_policies_evaluated = total_policies_evaluated.saturating_add(count);
        for encoded in 0..count {
            let mut digits = encoded;
            let mut action_by_outcome = Vec::with_capacity(source.outcomes.len());
            for _ in 0..source.outcomes.len() {
                let action_index = (digits % problem.action_ids.len() as u64) as usize;
                digits /= problem.action_ids.len() as u64;
                action_by_outcome.push(problem.action_ids[action_index].clone());
            }
            let actions = layout
                .profiles
                .iter()
                .map(|profile| action_by_outcome[profile[source_index]].clone())
                .collect();
            let policy = DeterministicPolicy {
                policy_id: format!("single-source-{}-{encoded}", source.source_id),
                action_by_joint_profile: actions,
            };
            let evaluation = evaluate_policy_robust(problem, &policy)?;
            let replace = match &best {
                None => true,
                Some(current) => {
                    evaluation.worst_case_expected_loss
                        < current.evaluation.worst_case_expected_loss - TOLERANCE
                        || ((evaluation.worst_case_expected_loss
                            - current.evaluation.worst_case_expected_loss)
                            .abs()
                            <= TOLERANCE
                            && (source.source_id.as_str(), &policy.action_by_joint_profile)
                                < (
                                    current.source_id.as_str(),
                                    &current.policy.action_by_joint_profile,
                                ))
                }
            };
            if replace {
                best = Some(BestSingleSourceResult {
                    source_id: source.source_id.clone(),
                    policy,
                    evaluation,
                    policies_evaluated: total_policies_evaluated,
                });
            }
        }
    }

    let mut result = best.ok_or(CouplingError::EmptyCollection("single-source policies"))?;
    result.policies_evaluated = total_policies_evaluated;
    Ok(result)
}

/// Construct the Bayes-optimal policy under a product/conditional-independence
/// coupling, then evaluate that fixed policy against unrestricted dependence.
/// This is a challenger baseline, never an implicit default assumption.
pub fn independence_pooling_baseline(
    problem: &CouplingProblem,
) -> Result<IndependencePoolingResult, CouplingError> {
    let layout = validate_problem(problem)?;
    let mut actions = Vec::with_capacity(layout.profiles.len());
    let mut expected_loss = 0.0;

    for profile in &layout.profiles {
        let mut state_mass = Vec::with_capacity(problem.states.len());
        let mut total_mass = 0.0;
        for state in &problem.states {
            let mut likelihood = 1.0;
            for (source_index, outcome_index) in profile.iter().enumerate() {
                likelihood *= state_source_probability(
                    &problem.sources[source_index],
                    *outcome_index,
                    &state.state_id,
                );
            }
            let mass = state.probability * likelihood;
            state_mass.push(mass);
            total_mass += mass;
        }

        let mut best_action = problem.action_ids[0].clone();
        let mut best_numerator = f64::INFINITY;
        for action_id in &problem.action_ids {
            let mut numerator = 0.0;
            for (state_index, state) in problem.states.iter().enumerate() {
                numerator += state_mass[state_index]
                    * problem.loss_by_action_state[action_id][&state.state_id];
            }
            if numerator < best_numerator - TOLERANCE
                || ((numerator - best_numerator).abs() <= TOLERANCE && action_id < &best_action)
            {
                best_numerator = numerator;
                best_action = action_id.clone();
            }
        }
        if total_mass > 0.0 {
            expected_loss += best_numerator;
        }
        actions.push(best_action);
    }

    let policy = DeterministicPolicy {
        policy_id: "independence-assuming-pooling".into(),
        action_by_joint_profile: actions,
    };
    let robust_evaluation = evaluate_policy_robust(problem, &policy)?;
    Ok(IndependencePoolingResult {
        policy,
        independence_assumption_expected_loss: expected_loss.clamp(0.0, 1.0),
        robust_evaluation,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn binary_problem() -> CouplingProblem {
        let states = vec![
            StatePrior {
                state_id: "H0".into(),
                probability: 0.5,
            },
            StatePrior {
                state_id: "H1".into(),
                probability: 0.5,
            },
        ];
        let source = |source_id: &str, p_one_h0: f64, p_one_h1: f64| SourceMarginal {
            source_id: source_id.into(),
            outcomes: vec![
                MarginalOutcome {
                    outcome_id: "zero".into(),
                    probability_by_state: BTreeMap::from([
                        ("H0".into(), 1.0 - p_one_h0),
                        ("H1".into(), 1.0 - p_one_h1),
                    ]),
                },
                MarginalOutcome {
                    outcome_id: "one".into(),
                    probability_by_state: BTreeMap::from([
                        ("H0".into(), p_one_h0),
                        ("H1".into(), p_one_h1),
                    ]),
                },
            ],
        };
        CouplingProblem {
            states,
            sources: vec![source("A", 0.2, 0.8), source("B", 0.3, 0.7)],
            action_ids: vec!["choose_H0".into(), "choose_H1".into()],
            loss_by_action_state: BTreeMap::from([
                (
                    "choose_H0".into(),
                    BTreeMap::from([("H0".into(), 0.0), ("H1".into(), 1.0)]),
                ),
                (
                    "choose_H1".into(),
                    BTreeMap::from([("H0".into(), 1.0), ("H1".into(), 0.0)]),
                ),
            ]),
        }
    }

    fn calibration_receipt() -> MarginalCalibrationReceipt {
        MarginalCalibrationReceipt {
            calibration_id: "calibration-test-v1".into(),
            method_id: "simultaneous-clopper-pearson-v1".into(),
            dataset_sha256: "a".repeat(64),
            sampling_assumption_id: "iid-independent-units-v1".into(),
            strata: vec![
                CalibrationStratum {
                    source_id: "A".into(),
                    state_id: "H0".into(),
                    sample_size: 60,
                    sampling_unit_id: "independent-episode".into(),
                },
                CalibrationStratum {
                    source_id: "A".into(),
                    state_id: "H1".into(),
                    sample_size: 60,
                    sampling_unit_id: "independent-episode".into(),
                },
                CalibrationStratum {
                    source_id: "B".into(),
                    state_id: "H0".into(),
                    sample_size: 55,
                    sampling_unit_id: "independent-episode".into(),
                },
                CalibrationStratum {
                    source_id: "B".into(),
                    state_id: "H1".into(),
                    sample_size: 65,
                    sampling_unit_id: "independent-episode".into(),
                },
            ],
            simultaneous_scope_sha256: "b".repeat(64),
            multiplicity_method_id: "bonferroni-familywise-v1".into(),
            nominal_simultaneous_coverage: 0.95,
        }
    }

    struct HoeffdingTestInputs {
        states: Vec<StatePrior>,
        sources: Vec<SourceOutcomeDefinition>,
        actions: Vec<String>,
        losses: BTreeMap<String, BTreeMap<String, f64>>,
        counts: Vec<MultinomialCalibrationStratumCounts>,
        config: HoeffdingCalibrationConfig,
    }

    fn hoeffding_inputs() -> HoeffdingTestInputs {
        let states = vec![
            StatePrior {
                state_id: "H0".into(),
                probability: 0.5,
            },
            StatePrior {
                state_id: "H1".into(),
                probability: 0.5,
            },
        ];
        let sources = vec![
            SourceOutcomeDefinition {
                source_id: "A".into(),
                outcome_ids: vec!["zero".into(), "one".into()],
            },
            SourceOutcomeDefinition {
                source_id: "B".into(),
                outcome_ids: vec!["zero".into(), "one".into()],
            },
        ];
        let actions = vec!["choose_H0".into(), "choose_H1".into()];
        let losses = BTreeMap::from([
            (
                "choose_H0".into(),
                BTreeMap::from([("H0".into(), 0.0), ("H1".into(), 1.0)]),
            ),
            (
                "choose_H1".into(),
                BTreeMap::from([("H0".into(), 1.0), ("H1".into(), 0.0)]),
            ),
        ]);
        let stratum = |source_id: &str, state_id: &str, n: usize, zero: usize, one: usize| {
            MultinomialCalibrationStratumCounts {
                source_id: source_id.into(),
                state_id: state_id.into(),
                sample_size: n,
                sampling_unit_id: "independent-episode-v1".into(),
                counts_by_outcome: BTreeMap::from([("zero".into(), zero), ("one".into(), one)]),
            }
        };
        let counts = vec![
            stratum("A", "H0", 40, 8, 32),
            stratum("A", "H1", 40, 36, 4),
            stratum("B", "H0", 40, 10, 30),
            stratum("B", "H1", 60, 20, 40),
        ];
        let config = HoeffdingCalibrationConfig {
            calibration_id: "hoeffding-calibration-v1".into(),
            dataset_sha256: "c".repeat(64),
            simultaneous_scope_sha256: "d".repeat(64),
            nominal_simultaneous_coverage: 0.95,
            iid_sampling_assumption_attested: true,
        };
        HoeffdingTestInputs {
            states,
            sources,
            actions,
            losses,
            counts,
            config,
        }
    }

    fn bounded_from_point(problem: &CouplingProblem, radius: f64) -> BoundedCouplingProblem {
        BoundedCouplingProblem {
            states: problem.states.clone(),
            sources: problem
                .sources
                .iter()
                .map(|source| IntervalSourceMarginal {
                    source_id: source.source_id.clone(),
                    outcomes: source
                        .outcomes
                        .iter()
                        .map(|outcome| IntervalMarginalOutcome {
                            outcome_id: outcome.outcome_id.clone(),
                            bounds_by_state: outcome
                                .probability_by_state
                                .iter()
                                .map(|(state_id, probability)| {
                                    (
                                        state_id.clone(),
                                        ProbabilityInterval {
                                            lower: (*probability - radius).max(0.0),
                                            upper: (*probability + radius).min(1.0),
                                        },
                                    )
                                })
                                .collect(),
                        })
                        .collect(),
                })
                .collect(),
            action_ids: problem.action_ids.clone(),
            loss_by_action_state: problem.loss_by_action_state.clone(),
            calibration: calibration_receipt(),
        }
    }

    fn policy_using_source_a() -> DeterministicPolicy {
        // Profiles: (A0,B0), (A0,B1), (A1,B0), (A1,B1).
        DeterministicPolicy {
            policy_id: "use-A-only".into(),
            action_by_joint_profile: vec![
                "choose_H0".into(),
                "choose_H0".into(),
                "choose_H1".into(),
                "choose_H1".into(),
            ],
        }
    }

    #[test]
    fn degenerate_marginal_intervals_match_point_coupling_oracle() {
        let point_problem = binary_problem();
        let bounded_problem = bounded_from_point(&point_problem, 0.0);
        let policy = policy_using_source_a();

        let point = evaluate_policy_robust(&point_problem, &policy).unwrap();
        let bounded =
            evaluate_policy_robust_with_marginal_intervals(&bounded_problem, &policy).unwrap();

        assert!(
            (point.worst_case_expected_loss - bounded.worst_case_expected_loss).abs()
                < WITNESS_TOLERANCE
        );
        assert_eq!(bounded.state_witnesses.len(), point.state_witnesses.len());
        assert_eq!(bounded.calibration, bounded_problem.calibration);
    }

    #[test]
    fn hoeffding_sample_size_calculator_meets_requested_half_width() {
        let cells = 8;
        let alpha = 0.05;
        let target = 0.1;
        let n = required_hoeffding_sample_size(cells, alpha, target).unwrap();
        let half_width = ((2.0 * cells as f64 / alpha).ln() / (2.0 * n as f64)).sqrt();
        let previous_half_width =
            ((2.0 * cells as f64 / alpha).ln() / (2.0 * (n - 1) as f64)).sqrt();

        assert!(half_width <= target);
        assert!(previous_half_width > target);
        assert!(matches!(
            required_hoeffding_sample_size(0, alpha, target),
            Err(CouplingError::EmptyCollection(_))
        ));
        assert!(matches!(
            required_hoeffding_sample_size(cells, 1.0, target),
            Err(CouplingError::InvalidCalibrationCoverage(_))
        ));
        assert!(matches!(
            required_hoeffding_sample_size(cells, alpha, 0.0),
            Err(CouplingError::InvalidCalibrationReceipt(_))
        ));
    }

    #[test]
    fn clopper_pearson_intervals_match_scipy_known_answers() {
        let zero = clopper_pearson_interval(0, 40, 0.00625).unwrap();
        assert_eq!(zero.lower, 0.0);
        assert!((zero.upper - 0.13429235941446302).abs() < 2.0e-12);

        let eight = clopper_pearson_interval(8, 40, 0.00625).unwrap();
        assert!((eight.lower - 0.0631095726949432).abs() < 2.0e-12);
        assert!((eight.upper - 0.41819452119827355).abs() < 2.0e-12);

        let thirty_two = clopper_pearson_interval(32, 40, 0.00625).unwrap();
        assert!((thirty_two.lower - 0.581805478801726).abs() < 2.0e-12);
        assert!((thirty_two.upper - 0.9368904273050567).abs() < 2.0e-12);

        let all = clopper_pearson_interval(40, 40, 0.00625).unwrap();
        assert!((all.lower - 0.8657076405855366).abs() < 2.0e-12);
        assert_eq!(all.upper, 1.0);
    }

    #[test]
    fn clopper_pearson_beta_quantiles_cover_large_counts_and_extreme_tails() {
        let n1 = clopper_pearson_interval(0, 1, 0.00625).unwrap();
        assert_eq!(n1.lower, 0.0);
        assert!((n1.upper - 0.996875).abs() < 2.0e-14);

        let n10 = clopper_pearson_interval(1, 10, 0.00625).unwrap();
        assert!((n10.lower - 0.000_312_940_324_851_321_6).abs() < 2.0e-12);
        assert!((n10.upper - 0.569_268_912_490_891).abs() < 2.0e-12);

        let n1000 = clopper_pearson_interval(1, 1_000, 0.00625).unwrap();
        assert!((n1000.lower - 3.129_888_110_817_647e-6).abs() < 2.0e-12);
        assert!((n1000.upper - 0.007_933_576_283_629_481).abs() < 2.0e-12);

        let million_zero = clopper_pearson_interval(0, 1_000_000, 0.00625).unwrap();
        assert_eq!(million_zero.lower, 0.0);
        assert!((million_zero.upper - 5.768_304_359_062_191e-6).abs() < 2.0e-12);

        let million_one = clopper_pearson_interval(1, 1_000_000, 0.00625).unwrap();
        assert!((million_one.lower - 3.129_893_004_029_545e-9).abs() < 2.0e-12);
        assert!((million_one.upper - 7.961_200_590_587_847e-6).abs() < 2.0e-12);

        let million_central = clopper_pearson_interval(500_000, 1_000_000, 0.00625).unwrap();
        assert!((million_central.lower - 0.498_632_318_506_715).abs() < 2.0e-10);
        assert!((million_central.upper - 0.501_367_681_493_285).abs() < 2.0e-10);
    }

    #[test]
    fn clopper_pearson_intervals_preserve_binomial_reflection_symmetry() {
        for trials in [1, 2, 10, 40, 100] {
            for successes in 0..=trials {
                let interval = clopper_pearson_interval(successes, trials, 0.0125).unwrap();
                let reflected =
                    clopper_pearson_interval(trials - successes, trials, 0.0125).unwrap();
                assert!((interval.lower - (1.0 - reflected.upper)).abs() < 2.0e-12);
                assert!((interval.upper - (1.0 - reflected.lower)).abs() < 2.0e-12);
            }
        }
    }

    #[test]
    fn clopper_pearson_builder_is_simultaneous_and_narrower_than_hoeffding_on_fixture() {
        let inputs = hoeffding_inputs();
        let hoeffding = build_hoeffding_bounded_problem(
            inputs.states.clone(),
            inputs.sources.clone(),
            inputs.actions.clone(),
            inputs.losses.clone(),
            inputs.counts.clone(),
            inputs.config.clone(),
        )
        .unwrap();
        let exact = build_clopper_pearson_bounded_problem(
            inputs.states,
            inputs.sources,
            inputs.actions,
            inputs.losses,
            inputs.counts,
            inputs.config,
        )
        .unwrap();

        assert_eq!(exact.probability_cell_count, 8);
        assert!((exact.familywise_alpha - 0.05).abs() < TOLERANCE);
        assert!((exact.conditional_simultaneous_coverage_lower_bound - 0.95).abs() < TOLERANCE);
        assert_eq!(
            exact.problem.calibration.method_id,
            "clopper-pearson-bonferroni-simultaneous-marginals-v1"
        );
        assert!(
            exact.maximum_half_width < hoeffding.maximum_half_width,
            "exact={} Hoeffding={}",
            exact.maximum_half_width,
            hoeffding.maximum_half_width
        );

        let policy = policy_using_source_a();
        let result =
            evaluate_policy_robust_with_marginal_intervals(&exact.problem, &policy).unwrap();
        assert!(result.worst_case_expected_loss.is_finite());
        assert_eq!(result.source_marginal_bounds, exact.problem.sources);
    }

    #[test]
    fn clopper_pearson_builder_widens_at_higher_simultaneous_coverage() {
        let inputs = hoeffding_inputs();
        let narrow = build_clopper_pearson_bounded_problem(
            inputs.states.clone(),
            inputs.sources.clone(),
            inputs.actions.clone(),
            inputs.losses.clone(),
            inputs.counts.clone(),
            inputs.config.clone(),
        )
        .unwrap();
        let mut stricter_config = inputs.config;
        stricter_config.nominal_simultaneous_coverage = 0.99;
        let wide = build_clopper_pearson_bounded_problem(
            inputs.states,
            inputs.sources,
            inputs.actions,
            inputs.losses,
            inputs.counts,
            stricter_config,
        )
        .unwrap();

        assert!(wide.maximum_half_width > narrow.maximum_half_width);
        for (source_index, source_narrow) in narrow.problem.sources.iter().enumerate() {
            for (outcome_index, outcome_narrow) in source_narrow.outcomes.iter().enumerate() {
                let outcome_wide = &wide.problem.sources[source_index].outcomes[outcome_index];
                for state_id in ["H0", "H1"] {
                    let before = outcome_narrow.bounds_by_state[state_id];
                    let after = outcome_wide.bounds_by_state[state_id];
                    assert!(after.lower <= before.lower + TOLERANCE);
                    assert!(after.upper + TOLERANCE >= before.upper);
                }
            }
        }
    }

    #[test]
    fn hoeffding_builder_constructs_simultaneous_stratified_bounds() {
        let HoeffdingTestInputs {
            states,
            sources,
            actions,
            losses,
            counts,
            config,
        } = hoeffding_inputs();
        let constructed =
            build_hoeffding_bounded_problem(states, sources, actions, losses, counts, config)
                .unwrap();

        assert_eq!(constructed.probability_cell_count, 8);
        assert!((constructed.familywise_alpha - 0.05).abs() < TOLERANCE);
        assert!(
            (constructed.conditional_simultaneous_coverage_lower_bound - 0.95).abs() < TOLERANCE
        );
        let expected_n40 = ((2.0 * 8.0_f64 / 0.05).ln() / (2.0 * 40.0)).sqrt();
        let expected_n60 = ((2.0 * 8.0_f64 / 0.05).ln() / (2.0 * 60.0)).sqrt();
        // The published result reports the widest *clipped interval*,
        // not the unclipped Hoeffding radius. The 10/40 stratum is widest.
        let expected_maximum_clipped_half_width = (0.25 + expected_n40) * 0.5;
        assert!(
            (constructed.maximum_half_width - expected_maximum_clipped_half_width).abs()
                < TOLERANCE
        );
        assert!(expected_n40 > expected_n60);

        assert_eq!(
            constructed.problem.calibration.method_id,
            "hoeffding-simultaneous-marginals-v1"
        );
        assert_eq!(constructed.problem.calibration.strata.len(), 4);
        assert_eq!(constructed.problem.sources.len(), 2);

        let a_h0_zero = constructed.problem.sources[0].outcomes[0].bounds_by_state["H0"];
        let expected_a_h0 = 8.0 / 40.0;
        assert!((a_h0_zero.lower - (expected_a_h0 - expected_n40).max(0.0)).abs() < TOLERANCE);
        assert!((a_h0_zero.upper - (expected_a_h0 + expected_n40).min(1.0)).abs() < TOLERANCE);

        let policy = policy_using_source_a();
        let evaluated =
            evaluate_policy_robust_with_marginal_intervals(&constructed.problem, &policy).unwrap();
        assert!(evaluated.worst_case_expected_loss.is_finite());
        assert_eq!(
            evaluated.calibration.strata,
            constructed.problem.calibration.strata
        );
    }

    #[test]
    fn hoeffding_builder_requires_iid_attestation() {
        let HoeffdingTestInputs {
            states,
            sources,
            actions,
            losses,
            counts,
            mut config,
        } = hoeffding_inputs();
        config.iid_sampling_assumption_attested = false;
        assert!(matches!(
            build_hoeffding_bounded_problem(states, sources, actions, losses, counts, config),
            Err(CouplingError::InvalidCalibrationReceipt(_))
        ));
    }

    #[test]
    fn hoeffding_builder_rejects_bad_count_totals_and_outcome_sets() {
        let HoeffdingTestInputs {
            states,
            sources,
            actions,
            losses,
            mut counts,
            config,
        } = hoeffding_inputs();
        counts[0].counts_by_outcome.insert("one".into(), 31);
        assert!(matches!(
            build_hoeffding_bounded_problem(
                states.clone(),
                sources.clone(),
                actions.clone(),
                losses.clone(),
                counts,
                config.clone()
            ),
            Err(CouplingError::InvalidCalibrationReceipt(_))
        ));

        let HoeffdingTestInputs {
            states,
            sources,
            actions,
            losses,
            mut counts,
            config,
        } = hoeffding_inputs();
        counts[0].counts_by_outcome.remove("one");
        counts[0].counts_by_outcome.insert("unexpected".into(), 32);
        assert!(matches!(
            build_hoeffding_bounded_problem(states, sources, actions, losses, counts, config),
            Err(CouplingError::InvalidCalibrationReceipt(_))
        ));
    }

    #[test]
    fn hoeffding_builder_rejects_duplicate_missing_and_empty_strata() {
        let HoeffdingTestInputs {
            states,
            sources,
            actions,
            losses,
            mut counts,
            config,
        } = hoeffding_inputs();
        counts[1].source_id = "A".into();
        counts[1].state_id = "H0".into();
        assert!(matches!(
            build_hoeffding_bounded_problem(
                states.clone(),
                sources.clone(),
                actions.clone(),
                losses.clone(),
                counts,
                config.clone()
            ),
            Err(CouplingError::InvalidCalibrationReceipt(_))
        ));

        let HoeffdingTestInputs {
            states,
            sources,
            actions,
            losses,
            mut counts,
            config,
        } = hoeffding_inputs();
        counts.pop();
        assert!(matches!(
            build_hoeffding_bounded_problem(states, sources, actions, losses, counts, config),
            Err(CouplingError::InvalidCalibrationReceipt(_))
        ));

        let HoeffdingTestInputs {
            states,
            sources,
            actions,
            losses,
            mut counts,
            config,
        } = hoeffding_inputs();
        counts[0].sample_size = 0;
        assert!(matches!(
            build_hoeffding_bounded_problem(states, sources, actions, losses, counts, config),
            Err(CouplingError::InvalidCalibrationReceipt(_))
        ));
    }

    #[test]
    fn hoeffding_builder_rejects_invalid_coverage_and_digest() {
        let HoeffdingTestInputs {
            states,
            sources,
            actions,
            losses,
            counts,
            mut config,
        } = hoeffding_inputs();
        config.nominal_simultaneous_coverage = 1.0;
        assert!(matches!(
            build_hoeffding_bounded_problem(states, sources, actions, losses, counts, config),
            Err(CouplingError::InvalidCalibrationCoverage(_))
        ));

        let HoeffdingTestInputs {
            states,
            sources,
            actions,
            losses,
            counts,
            mut config,
        } = hoeffding_inputs();
        config.dataset_sha256 = "wrong".into();
        assert!(matches!(
            build_hoeffding_bounded_problem(states, sources, actions, losses, counts, config),
            Err(CouplingError::InvalidCalibrationReceipt(_))
        ));
    }

    #[test]
    fn stricter_hoeffding_coverage_widens_all_bounds() {
        let HoeffdingTestInputs {
            states,
            sources,
            actions,
            losses,
            counts,
            config: mut config95,
        } = hoeffding_inputs();
        let result95 = build_hoeffding_bounded_problem(
            states,
            sources,
            actions,
            losses,
            counts.clone(),
            config95.clone(),
        )
        .unwrap();
        config95.nominal_simultaneous_coverage = 0.99;
        let result99 = build_hoeffding_bounded_problem(
            result95.problem.states.clone(),
            vec![
                SourceOutcomeDefinition {
                    source_id: "A".into(),
                    outcome_ids: vec!["zero".into(), "one".into()],
                },
                SourceOutcomeDefinition {
                    source_id: "B".into(),
                    outcome_ids: vec!["zero".into(), "one".into()],
                },
            ],
            result95.problem.action_ids.clone(),
            result95.problem.loss_by_action_state.clone(),
            counts,
            config95,
        )
        .unwrap();

        assert!(result99.maximum_half_width > result95.maximum_half_width);
        for (source_index, source95) in result95.problem.sources.iter().enumerate() {
            let source99 = &result99.problem.sources[source_index];
            for (outcome_index, outcome95) in source95.outcomes.iter().enumerate() {
                let outcome99 = &source99.outcomes[outcome_index];
                for state in ["H0", "H1"] {
                    let b95 = outcome95.bounds_by_state[state];
                    let b99 = outcome99.bounds_by_state[state];
                    assert!(b99.lower <= b95.lower + TOLERANCE);
                    assert!(b99.upper + TOLERANCE >= b95.upper);
                }
            }
        }
    }

    #[test]
    fn degenerate_interval_policy_search_matches_point_marginal_search() {
        let point_problem = binary_problem();
        let bounded_problem = bounded_from_point(&point_problem, 0.0);
        let point = optimize_deterministic_policy(&point_problem).unwrap();
        let bounded = optimize_bounded_deterministic_policy(&bounded_problem).unwrap();

        assert_eq!(point.policies_evaluated, bounded.policies_evaluated);
        assert!(
            (point.evaluation.worst_case_expected_loss
                - bounded.evaluation.worst_case_expected_loss)
                .abs()
                < WITNESS_TOLERANCE
        );
        assert_eq!(
            bounded.evaluation.source_marginal_bounds,
            bounded_problem.sources
        );
    }

    #[test]
    fn widening_marginal_intervals_cannot_improve_fixed_policy_worst_case_loss() {
        let point_problem = binary_problem();
        let policy = policy_using_source_a();
        let narrow = bounded_from_point(&point_problem, 0.05);
        let wide = bounded_from_point(&point_problem, 0.20);

        let narrow_result =
            evaluate_policy_robust_with_marginal_intervals(&narrow, &policy).unwrap();
        let wide_result = evaluate_policy_robust_with_marginal_intervals(&wide, &policy).unwrap();

        assert!(
            wide_result.worst_case_expected_loss + WITNESS_TOLERANCE
                >= narrow_result.worst_case_expected_loss
        );
        for witness in &wide_result.state_witnesses {
            let total: f64 = witness.joint_probabilities.iter().sum();
            assert!((total - 1.0).abs() < WITNESS_TOLERANCE);
            for (source_index, source) in wide.sources.iter().enumerate() {
                let marginal = &witness.marginal_witnesses[source_index];
                assert_eq!(marginal.source_id, source.source_id);
                let state_id = &witness.state_id;
                let mut marginal_sum = 0.0;
                for (outcome_index, outcome) in source.outcomes.iter().enumerate() {
                    let probability = marginal.probabilities_by_outcome[outcome_index];
                    let bounds = outcome.bounds_by_state[state_id];
                    assert!(probability >= bounds.lower - WITNESS_TOLERANCE);
                    assert!(probability <= bounds.upper + WITNESS_TOLERANCE);
                    marginal_sum += probability;
                }
                assert!((marginal_sum - 1.0).abs() < WITNESS_TOLERANCE);
            }
        }
    }

    #[test]
    fn infeasible_interval_mass_is_rejected() {
        let mut bounded = bounded_from_point(&binary_problem(), 0.0);
        bounded.sources[0].outcomes[0].bounds_by_state.insert(
            "H0".into(),
            ProbabilityInterval {
                lower: 0.7,
                upper: 0.9,
            },
        );
        bounded.sources[0].outcomes[1].bounds_by_state.insert(
            "H0".into(),
            ProbabilityInterval {
                lower: 0.7,
                upper: 0.9,
            },
        );

        assert!(matches!(
            validate_bounded_problem(&bounded),
            Err(CouplingError::MarginalIntervalsInfeasible { .. })
        ));
    }

    #[test]
    fn malformed_interval_and_calibration_receipts_fail_closed() {
        let mut invalid_interval = bounded_from_point(&binary_problem(), 0.0);
        invalid_interval.sources[0].outcomes[0]
            .bounds_by_state
            .insert(
                "H0".into(),
                ProbabilityInterval {
                    lower: 0.8,
                    upper: 0.2,
                },
            );
        assert!(matches!(
            validate_bounded_problem(&invalid_interval),
            Err(CouplingError::InvalidProbabilityInterval { .. })
        ));

        let mut invalid_digest = bounded_from_point(&binary_problem(), 0.0);
        invalid_digest.calibration.dataset_sha256 = "not-a-digest".into();
        assert!(matches!(
            validate_bounded_problem(&invalid_digest),
            Err(CouplingError::InvalidCalibrationReceipt(_))
        ));

        let mut invalid_coverage = bounded_from_point(&binary_problem(), 0.0);
        invalid_coverage.calibration.nominal_simultaneous_coverage = 1.0;
        assert!(matches!(
            validate_bounded_problem(&invalid_coverage),
            Err(CouplingError::InvalidCalibrationCoverage(_))
        ));

        let mut missing_stratum = bounded_from_point(&binary_problem(), 0.0);
        missing_stratum.calibration.strata.pop();
        assert!(matches!(
            validate_bounded_problem(&missing_stratum),
            Err(CouplingError::InvalidCalibrationReceipt(_))
        ));

        let mut duplicate_stratum = bounded_from_point(&binary_problem(), 0.0);
        duplicate_stratum.calibration.strata[1] = duplicate_stratum.calibration.strata[0].clone();
        assert!(matches!(
            validate_bounded_problem(&duplicate_stratum),
            Err(CouplingError::InvalidCalibrationReceipt(_))
        ));
    }

    #[test]
    fn binary_state_binary_action_theorem_control_matches_best_source() {
        let problem = binary_problem();
        let source_policy = best_single_source_policy(&problem).unwrap();
        let joint_policy = optimize_deterministic_policy(&problem).unwrap();
        assert_eq!(source_policy.source_id, "A");
        assert!(
            (source_policy.evaluation.worst_case_expected_loss - 0.2).abs() < WITNESS_TOLERANCE
        );
        assert!(
            (joint_policy.evaluation.worst_case_expected_loss
                - source_policy.evaluation.worst_case_expected_loss)
                .abs()
                < WITNESS_TOLERANCE
        );
        assert_eq!(joint_policy.policies_evaluated, 16);
    }

    #[test]
    fn fixed_policy_returns_marginal_feasible_witnesses() {
        let problem = binary_problem();
        let result = evaluate_policy_robust(&problem, &policy_using_source_a()).unwrap();
        assert!((result.worst_case_expected_loss - 0.2).abs() < WITNESS_TOLERANCE);
        assert_eq!(result.state_witnesses.len(), 2);
        for witness in &result.state_witnesses {
            let total: f64 = witness.joint_probabilities.iter().sum();
            assert!((total - 1.0).abs() < WITNESS_TOLERANCE);
            let p_a_one = witness.joint_probabilities[2] + witness.joint_probabilities[3];
            let p_b_one = witness.joint_probabilities[1] + witness.joint_probabilities[3];
            let state = problem
                .states
                .iter()
                .find(|s| s.state_id == witness.state_id)
                .unwrap();
            let expected_a = state_source_probability(&problem.sources[0], 1, &state.state_id);
            let expected_b = state_source_probability(&problem.sources[1], 1, &state.state_id);
            assert!((p_a_one - expected_a).abs() < WITNESS_TOLERANCE);
            assert!((p_b_one - expected_b).abs() < WITNESS_TOLERANCE);
        }
    }

    #[test]
    fn independence_policy_is_reported_separately_from_robust_value() {
        let problem = binary_problem();
        let result = independence_pooling_baseline(&problem).unwrap();
        assert!(result.independence_assumption_expected_loss.is_finite());
        assert!(
            result.robust_evaluation.worst_case_expected_loss + WITNESS_TOLERANCE
                >= result.independence_assumption_expected_loss
        );
    }

    #[test]
    fn copied_source_does_not_create_independent_information() {
        let mut problem = binary_problem();
        let mut copy = problem.sources[0].clone();
        copy.source_id = "A-copy".into();
        problem.sources.push(copy);
        let result = optimize_deterministic_policy(&problem).unwrap();
        assert!((result.evaluation.worst_case_expected_loss - 0.2).abs() < WITNESS_TOLERANCE);
    }

    #[test]
    fn frozen_three_state_three_action_fixture_joint_policy_beats_best_source() {
        // Exploratory fixture found with deterministic generator seed 14437
        // (trial 22, one-based) and then frozen. This is an existence
        // regression only, not a population estimate or general theorem.
        let states = vec![
            StatePrior {
                state_id: "s0".into(),
                probability: 0.23910574654447095,
            },
            StatePrior {
                state_id: "s1".into(),
                probability: 0.5028891420146819,
            },
            StatePrior {
                state_id: "s2".into(),
                probability: 0.2580051114408472,
            },
        ];
        let make_source = |source_id: &str, probabilities_one: [f64; 3]| {
            let state_ids = ["s0", "s1", "s2"];
            SourceMarginal {
                source_id: source_id.into(),
                outcomes: vec![
                    MarginalOutcome {
                        outcome_id: "zero".into(),
                        probability_by_state: state_ids
                            .iter()
                            .enumerate()
                            .map(|(index, state_id)| {
                                ((*state_id).into(), 1.0 - probabilities_one[index])
                            })
                            .collect(),
                    },
                    MarginalOutcome {
                        outcome_id: "one".into(),
                        probability_by_state: state_ids
                            .iter()
                            .enumerate()
                            .map(|(index, state_id)| ((*state_id).into(), probabilities_one[index]))
                            .collect(),
                    },
                ],
            }
        };
        let problem = CouplingProblem {
            states,
            sources: vec![
                make_source(
                    "A",
                    [0.7783419261711021, 0.06612214679047064, 0.25892067856206846],
                ),
                make_source(
                    "B",
                    [0.8563812908420361, 0.8875500715097798, 0.15200328739391328],
                ),
            ],
            action_ids: vec!["act0".into(), "act1".into(), "act2".into()],
            loss_by_action_state: BTreeMap::from([
                (
                    "act0".into(),
                    BTreeMap::from([
                        ("s0".into(), 0.0),
                        ("s1".into(), 0.7598484017075817),
                        ("s2".into(), 1.0),
                    ]),
                ),
                (
                    "act1".into(),
                    BTreeMap::from([
                        ("s0".into(), 0.7818144323733482),
                        ("s1".into(), 0.12522220055374073),
                        ("s2".into(), 1.0),
                    ]),
                ),
                (
                    "act2".into(),
                    BTreeMap::from([("s0".into(), 1.0), ("s1".into(), 1.0), ("s2".into(), 0.0)]),
                ),
            ]),
        };

        let joint = optimize_deterministic_policy(&problem).unwrap();
        let best_source = best_single_source_policy(&problem).unwrap();
        assert_eq!(best_source.source_id, "B");
        assert!(
            (joint.evaluation.worst_case_expected_loss - 0.24853772585233552).abs()
                < WITNESS_TOLERANCE
        );
        assert!(
            (best_source.evaluation.worst_case_expected_loss - 0.3460878904496811).abs()
                < WITNESS_TOLERANCE
        );
        assert!(
            joint.evaluation.worst_case_expected_loss + 0.09
                < best_source.evaluation.worst_case_expected_loss
        );
    }

    #[test]
    fn three_sources_and_three_outcomes_are_supported_with_witness_check() {
        let states = vec![
            StatePrior {
                state_id: "s0".into(),
                probability: 0.4,
            },
            StatePrior {
                state_id: "s1".into(),
                probability: 0.6,
            },
        ];
        let make_source = |source_id: &str, rows: [[f64; 3]; 2]| SourceMarginal {
            source_id: source_id.into(),
            outcomes: (0..3)
                .map(|index| MarginalOutcome {
                    outcome_id: format!("o{index}"),
                    probability_by_state: BTreeMap::from([
                        ("s0".into(), rows[0][index]),
                        ("s1".into(), rows[1][index]),
                    ]),
                })
                .collect(),
        };
        let problem = CouplingProblem {
            states,
            sources: vec![
                make_source("A", [[0.2, 0.5, 0.3], [0.4, 0.2, 0.4]]),
                make_source("B", [[0.3, 0.3, 0.4], [0.1, 0.6, 0.3]]),
                make_source("C", [[0.4, 0.2, 0.4], [0.3, 0.3, 0.4]]),
            ],
            action_ids: vec!["x".into(), "y".into()],
            loss_by_action_state: BTreeMap::from([
                (
                    "x".into(),
                    BTreeMap::from([("s0".into(), 0.0), ("s1".into(), 1.0)]),
                ),
                (
                    "y".into(),
                    BTreeMap::from([("s0".into(), 1.0), ("s1".into(), 0.0)]),
                ),
            ]),
        };
        let policy = DeterministicPolicy {
            policy_id: "all-o0-means-x".into(),
            action_by_joint_profile: (0..27)
                .map(|index| {
                    if index % 3 == 0 {
                        "x".into()
                    } else {
                        "y".into()
                    }
                })
                .collect(),
        };
        let result = evaluate_policy_robust(&problem, &policy).unwrap();
        // Independent SciPy/HiGHS LP reference: state-wise worst-case
        // losses are 0.60 and 0.30; weighted by the declared prior, 0.42.
        assert!((result.worst_case_expected_loss - 0.42).abs() < WITNESS_TOLERANCE);
        assert_eq!(result.state_witnesses.len(), 2);
        assert!(
            (result.state_witnesses[0].worst_case_expected_loss - 0.60).abs() < WITNESS_TOLERANCE
        );
        assert!(
            (result.state_witnesses[1].worst_case_expected_loss - 0.30).abs() < WITNESS_TOLERANCE
        );
        assert!(
            result
                .state_witnesses
                .iter()
                .all(|w| w.joint_probabilities.len() == 27)
        );
    }

    #[test]
    fn malformed_marginal_mass_is_rejected() {
        let mut problem = binary_problem();
        problem.sources[0].outcomes[1]
            .probability_by_state
            .insert("H0".into(), 0.4);
        assert!(matches!(
            validate_problem(&problem),
            Err(CouplingError::ProbabilityMassNotNormalized { .. })
        ));
    }

    #[test]
    fn unknown_state_key_is_rejected() {
        let mut problem = binary_problem();
        problem.sources[0].outcomes[0]
            .probability_by_state
            .insert("hidden-extra".into(), 0.1);
        assert!(matches!(
            validate_problem(&problem),
            Err(CouplingError::UnknownState { .. })
        ));
    }

    #[test]
    fn malformed_policy_shape_and_actions_are_rejected() {
        let problem = binary_problem();
        let short = DeterministicPolicy {
            policy_id: "short".into(),
            action_by_joint_profile: vec!["choose_H0".into()],
        };
        assert!(matches!(
            evaluate_policy_robust(&problem, &short),
            Err(CouplingError::PolicyLengthMismatch { .. })
        ));
        let invalid = DeterministicPolicy {
            policy_id: "unknown-action".into(),
            action_by_joint_profile: vec!["made-up".into(); 4],
        };
        assert!(matches!(
            evaluate_policy_robust(&problem, &invalid),
            Err(CouplingError::UnknownPolicyAction(_))
        ));
    }

    #[test]
    fn exact_policy_search_is_bounded_before_enumeration() {
        let mut problem = binary_problem();
        problem.sources[0].outcomes = (0..8)
            .map(|index| MarginalOutcome {
                outcome_id: format!("a{index}"),
                probability_by_state: BTreeMap::from([("H0".into(), 0.125), ("H1".into(), 0.125)]),
            })
            .collect();
        problem.sources[1].outcomes = (0..8)
            .map(|index| MarginalOutcome {
                outcome_id: format!("b{index}"),
                probability_by_state: BTreeMap::from([("H0".into(), 0.125), ("H1".into(), 0.125)]),
            })
            .collect();
        assert!(matches!(
            optimize_deterministic_policy(&problem),
            Err(CouplingError::PolicySpaceTooLarge { .. })
        ));
    }

    #[test]
    fn binary_transport_grid_matches_closed_form_frechet_bounds() {
        let objective_sets = [
            [0.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.3, 0.1, 0.8, 0.4],
            [0.7, 0.4, 0.1, 0.6],
        ];

        for a_step in 0..=10 {
            for b_step in 0..=10 {
                let p_a_one = a_step as f64 / 10.0;
                let p_b_one = b_step as f64 / 10.0;
                let source = |source_id: &str, probability_one: f64| SourceMarginal {
                    source_id: source_id.into(),
                    outcomes: vec![
                        MarginalOutcome {
                            outcome_id: "zero".into(),
                            probability_by_state: BTreeMap::from([(
                                "H".into(),
                                1.0 - probability_one,
                            )]),
                        },
                        MarginalOutcome {
                            outcome_id: "one".into(),
                            probability_by_state: BTreeMap::from([("H".into(), probability_one)]),
                        },
                    ],
                };
                let lower = 0.0_f64.max(p_a_one + p_b_one - 1.0);
                let upper = p_a_one.min(p_b_one);

                for coefficients in objective_sets {
                    let action_ids: Vec<String> =
                        (0..4).map(|index| format!("cell-{index}")).collect();
                    let loss_by_action_state = coefficients
                        .iter()
                        .enumerate()
                        .map(|(index, loss)| {
                            (
                                format!("cell-{index}"),
                                BTreeMap::from([("H".into(), *loss)]),
                            )
                        })
                        .collect();
                    let problem = CouplingProblem {
                        states: vec![StatePrior {
                            state_id: "H".into(),
                            probability: 1.0,
                        }],
                        sources: vec![source("A", p_a_one), source("B", p_b_one)],
                        action_ids: action_ids.clone(),
                        loss_by_action_state,
                    };
                    let policy = DeterministicPolicy {
                        policy_id: "cell-loss-policy".into(),
                        action_by_joint_profile: action_ids,
                    };

                    let evaluate_at = |joint_11: f64| {
                        let q_00 = 1.0 - p_a_one - p_b_one + joint_11;
                        let q_01 = p_b_one - joint_11;
                        let q_10 = p_a_one - joint_11;
                        let q_11 = joint_11;
                        coefficients[0] * q_00
                            + coefficients[1] * q_01
                            + coefficients[2] * q_10
                            + coefficients[3] * q_11
                    };
                    let expected = evaluate_at(lower).max(evaluate_at(upper));
                    let actual = evaluate_policy_robust(&problem, &policy)
                        .unwrap()
                        .worst_case_expected_loss;
                    assert!(
                        (actual - expected).abs() < WITNESS_TOLERANCE,
                        "marginals ({p_a_one}, {p_b_one}), coefficients {coefficients:?}: {actual} != {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn duplicated_action_and_source_ids_are_rejected() {
        let mut problem = binary_problem();
        problem.action_ids.push("choose_H0".into());
        assert!(matches!(
            validate_problem(&problem),
            Err(CouplingError::DuplicateIdentifier {
                field: "action",
                ..
            })
        ));
        let mut problem = binary_problem();
        problem.sources.push(problem.sources[0].clone());
        assert!(matches!(
            validate_problem(&problem),
            Err(CouplingError::DuplicateIdentifier {
                field: "source",
                ..
            })
        ));
    }

    #[test]
    fn simplex_solves_a_known_two_by_two_transport_problem() {
        // Maximize 1*q11 subject to both Bernoulli marginals being 0.5.
        // Frechet upper bound is q11 = 0.5.
        let a = vec![
            vec![1.0, 1.0, 1.0, 1.0],
            vec![1.0, 1.0, 0.0, 0.0],
            vec![1.0, 0.0, 1.0, 0.0],
            vec![-1.0, -1.0, -1.0, -1.0],
            vec![-1.0, -1.0, 0.0, 0.0],
            vec![-1.0, 0.0, -1.0, 0.0],
        ];
        let b = vec![1.0, 0.5, 0.5, -1.0, -0.5, -0.5];
        let c = vec![0.0, 0.0, 0.0, 1.0];
        let (solution, objective, _) = Simplex::new(&a, &b, &c).solve().unwrap();
        assert!((objective - 0.5).abs() < WITNESS_TOLERANCE);
        assert!((solution.iter().sum::<f64>() - 1.0).abs() < WITNESS_TOLERANCE);
    }
}
