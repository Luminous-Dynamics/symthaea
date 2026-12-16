#![forbid(unsafe_code)]
// Copyright (C) 2026 Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Exact finite-state inference alongside the crate's belief-propagation API.
//!
//! This module is deliberately separate from loopy belief propagation. It uses
//! dense log-domain variable elimination and is exact when it completes within
//! the declared table-entry budget. Its worst-case cost is exponential in
//! induced width.
//!
//! Hard constraints, hard observations, and soft likelihood potentials have
//! separate types and execution paths. A soft likelihood can change weighted
//! probabilities but cannot remove a state from hard support. A hard
//! observation can restrict support. Neither operation is a causal
//! intervention; a do-operation requires an explicit structural causal model
//! and is not represented here.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

pub type ExactResult<T> = std::result::Result<T, ExactInferenceError>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExactInferenceError {
    ZeroCardinality {
        variable: usize,
    },
    InvalidScope,
    FactorLength {
        expected: usize,
        actual: usize,
    },
    InvalidFactorValue,
    DuplicateSlot {
        name: String,
    },
    InvalidContext {
        reason: &'static str,
    },
    ResourceLimit {
        required_entries: usize,
        limit: usize,
    },
    CardinalityOverflow,
    InternalPlanMismatch,
}

impl fmt::Display for ExactInferenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroCardinality { variable } => {
                write!(f, "variable {variable} has zero cardinality")
            }
            Self::InvalidScope => write!(
                f,
                "factor or query scope must be sorted, unique and in range"
            ),
            Self::FactorLength { expected, actual } => write!(
                f,
                "factor table length {actual} differs from expected {expected}"
            ),
            Self::InvalidFactorValue => write!(
                f,
                "factor weights must be finite and nonnegative; log factors may be finite or negative infinity"
            ),
            Self::DuplicateSlot { name } => {
                write!(f, "duplicate or empty dynamic slot name: {name}")
            }
            Self::InvalidContext { reason } => write!(f, "invalid inference context: {reason}"),
            Self::ResourceLimit {
                required_entries,
                limit,
            } => write!(
                f,
                "intermediate factor needs {required_entries} entries; budget is {limit}"
            ),
            Self::CardinalityOverflow => write!(f, "factor table cardinality overflow"),
            Self::InternalPlanMismatch => {
                write!(f, "compiled elimination plan is internally inconsistent")
            }
        }
    }
}
impl std::error::Error for ExactInferenceError {}

fn checked_entries(cards: &[usize]) -> ExactResult<usize> {
    cards.iter().try_fold(1usize, |acc, c| {
        acc.checked_mul(*c)
            .ok_or(ExactInferenceError::CardinalityOverflow)
    })
}
fn decode_index(mut flat: usize, cards: &[usize]) -> Vec<usize> {
    let mut states = vec![0; cards.len()];
    for i in (0..cards.len()).rev() {
        states[i] = flat % cards[i];
        flat /= cards[i];
    }
    states
}
fn log_add_exp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}
fn log_sum_exp(values: &[f64]) -> f64 {
    values.iter().copied().fold(f64::NEG_INFINITY, log_add_exp)
}
fn same_table(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// A dense factor in log space. Negative infinity represents zero weight.
#[derive(Debug, Clone, PartialEq)]
pub struct ExactFactor {
    pub scope: Vec<usize>,
    pub cardinalities: Vec<usize>,
    pub log_values: Vec<f64>,
    pub name: String,
}
impl ExactFactor {
    fn new(
        scope: Vec<usize>,
        cardinalities: Vec<usize>,
        log_values: Vec<f64>,
        name: impl Into<String>,
    ) -> ExactResult<Self> {
        if scope.windows(2).any(|w| w[0] >= w[1]) || scope.len() != cardinalities.len() {
            return Err(ExactInferenceError::InvalidScope);
        }
        if cardinalities.iter().any(|c| *c == 0) {
            return Err(ExactInferenceError::CardinalityOverflow);
        }
        let expected = checked_entries(&cardinalities)?;
        if log_values.len() != expected {
            return Err(ExactInferenceError::FactorLength {
                expected,
                actual: log_values.len(),
            });
        }
        if log_values.iter().any(|v| v.is_nan() || *v == f64::INFINITY) {
            return Err(ExactInferenceError::InvalidFactorValue);
        }
        Ok(Self {
            scope,
            cardinalities,
            log_values,
            name: name.into(),
        })
    }
    fn neutral(
        scope: Vec<usize>,
        cardinalities: Vec<usize>,
        name: impl Into<String>,
    ) -> ExactResult<Self> {
        let len = checked_entries(&cardinalities)?;
        Self::new(scope, cardinalities, vec![0.0; len], name)
    }
    fn from_weights(
        scope: Vec<usize>,
        cardinalities: Vec<usize>,
        weights: Vec<f64>,
        name: impl Into<String>,
    ) -> ExactResult<Self> {
        if weights.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err(ExactInferenceError::InvalidFactorValue);
        }
        let logs = weights
            .into_iter()
            .map(|v| if v == 0.0 { f64::NEG_INFINITY } else { v.ln() })
            .collect();
        Self::new(scope, cardinalities, logs, name)
    }
    fn hard(
        scope: Vec<usize>,
        cardinalities: Vec<usize>,
        allowed: Vec<bool>,
        name: impl Into<String>,
    ) -> ExactResult<Self> {
        let logs = allowed
            .into_iter()
            .map(|ok| if ok { 0.0 } else { f64::NEG_INFINITY })
            .collect();
        Self::new(scope, cardinalities, logs, name)
    }
}

/// An exact factor graph with explicit hard support and soft potentials.
#[derive(Debug, Clone)]
pub struct ExactFactorGraph {
    cardinalities: Vec<usize>,
    hard_factors: Vec<ExactFactor>,
    potentials: Vec<ExactFactor>,
}
impl ExactFactorGraph {
    /// An empty vector represents a valid scalar model with one empty assignment.
    pub fn new(cardinalities: Vec<usize>) -> ExactResult<Self> {
        if let Some(variable) = cardinalities.iter().position(|c| *c == 0) {
            return Err(ExactInferenceError::ZeroCardinality { variable });
        }
        Ok(Self {
            cardinalities,
            hard_factors: Vec::new(),
            potentials: Vec::new(),
        })
    }
    pub fn variable_count(&self) -> usize {
        self.cardinalities.len()
    }
    pub fn cardinalities(&self) -> &[usize] {
        &self.cardinalities
    }
    fn validate_scope(&self, scope: &[usize]) -> ExactResult<Vec<usize>> {
        if scope.windows(2).any(|w| w[0] >= w[1])
            || scope.iter().any(|v| *v >= self.cardinalities.len())
        {
            return Err(ExactInferenceError::InvalidScope);
        }
        Ok(scope.iter().map(|v| self.cardinalities[*v]).collect())
    }
    /// Add a hard Boolean factor. True means admissible; false is forbidden.
    pub fn add_hard_factor(
        &mut self,
        scope: Vec<usize>,
        allowed: Vec<bool>,
        name: impl Into<String>,
    ) -> ExactResult<()> {
        let cards = self.validate_scope(&scope)?;
        self.hard_factors
            .push(ExactFactor::hard(scope, cards, allowed, name)?);
        Ok(())
    }
    /// Add a nonnegative multiplicative potential. Zero weight does not alter
    /// hard support; it only assigns zero probability mass.
    pub fn add_potential(
        &mut self,
        scope: Vec<usize>,
        weights: Vec<f64>,
        name: impl Into<String>,
    ) -> ExactResult<()> {
        let cards = self.validate_scope(&scope)?;
        self.potentials
            .push(ExactFactor::from_weights(scope, cards, weights, name)?);
        Ok(())
    }
}

/// A dynamic soft likelihood/scenario factor with a fixed scope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DynamicPotentialSlot {
    pub name: String,
    pub scope: Vec<usize>,
}
/// A dynamic hard observation of one variable. None means unobserved;
/// Some(state) restricts the variable to exactly that state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HardEvidenceSlot {
    pub name: String,
    pub variable: usize,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExactEliminationOrder {
    MinFill,
    Natural,
    Reverse,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExactInferenceStatus {
    Exact,
    InfeasibleHardSupport,
    ZeroPriorMassOnHardSupport,
}

/// Context values are separate by semantic type. Dynamic potentials are
/// nonnegative likelihood/scenario weights; hard evidence is a state
/// observation. Neither is a causal intervention.
#[derive(Debug, Clone, Default)]
pub struct ExactInferenceContext {
    pub potentials: BTreeMap<String, Vec<f64>>,
    pub hard_evidence: BTreeMap<String, Option<usize>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExactProjectionResult {
    pub retained_variables: Vec<usize>,
    pub retained_cardinalities: Vec<usize>,
    /// Log number of hard-feasible hidden completions for each retained assignment.
    pub hard_log_completion_counts: Vec<f64>,
    /// Boolean hard support, independent of soft potential mass.
    pub hard_support: Vec<bool>,
    /// Log unnormalized weighted mass for each retained assignment.
    pub log_weighted_masses: Vec<f64>,
    /// Normalized marginal over retained variables, or all zeros if total mass is zero.
    pub conditional_probabilities: Vec<f64>,
    pub log_normalizer: f64,
    pub hard_feasible_assignments: usize,
    pub prior_zero_but_hard_feasible: usize,
    pub status: ExactInferenceStatus,
    pub hard_buckets_recomputed: usize,
    pub weighted_buckets_recomputed: usize,
    pub total_buckets: usize,
}

#[derive(Debug, Clone)]
struct EliminationStep {
    variable: usize,
    input_ids: Vec<usize>,
    union_scope: Vec<usize>,
    output_scope: Vec<usize>,
    output_id: usize,
    free_variable: bool,
}
#[derive(Debug, Clone, Copy)]
enum InputKind {
    Hard(usize),
    Potential(usize),
    DynamicPotential(usize),
    HardEvidence(usize),
    Anchor(usize),
}
#[derive(Debug, Clone)]
struct PassCache {
    last_inputs: Option<Vec<Vec<f64>>>,
    outputs: Vec<Option<Vec<f64>>>,
}
impl PassCache {
    fn new(step_count: usize) -> Self {
        Self {
            last_inputs: None,
            outputs: vec![None; step_count],
        }
    }
}

/// Persistent exact query plan. Scope structure and bucket wiring are compiled
/// once; repeated contexts recompute only buckets downstream of changed inputs.
#[derive(Debug)]
pub struct ExactQueryPlan {
    cardinalities: Vec<usize>,
    retained: Vec<usize>,
    retained_cardinalities: Vec<usize>,
    dynamic_potentials: Vec<DynamicPotentialSlot>,
    hard_evidence_slots: Vec<HardEvidenceSlot>,
    static_hard: Vec<ExactFactor>,
    static_potentials: Vec<ExactFactor>,
    anchors: Vec<ExactFactor>,
    input_kinds: Vec<InputKind>,
    all_scopes: Vec<Vec<usize>>,
    steps: Vec<EliminationStep>,
    final_ids: Vec<usize>,
    final_scope: Vec<usize>,
    elimination_order: Vec<usize>,
    max_factor_entries: usize,
    peak_factor_entries: usize,
    peak_scope_variables: usize,
    hard_cache: PassCache,
    weighted_cache: PassCache,
    evaluation_count: usize,
}
impl ExactQueryPlan {
    pub fn compile(
        graph: &ExactFactorGraph,
        retained_variables: &[usize],
        mut dynamic_potentials: Vec<DynamicPotentialSlot>,
        mut hard_evidence_slots: Vec<HardEvidenceSlot>,
        order: ExactEliminationOrder,
        max_factor_entries: usize,
    ) -> ExactResult<Self> {
        if max_factor_entries == 0 {
            return Err(ExactInferenceError::ResourceLimit {
                required_entries: 1,
                limit: 0,
            });
        }
        let retained_set: BTreeSet<usize> = retained_variables.iter().copied().collect();
        if retained_set.len() != retained_variables.len()
            || retained_set.iter().any(|v| *v >= graph.variable_count())
        {
            return Err(ExactInferenceError::InvalidScope);
        }
        let retained: Vec<usize> = retained_set.iter().copied().collect();
        let retained_cardinalities: Vec<usize> =
            retained.iter().map(|v| graph.cardinalities[*v]).collect();

        dynamic_potentials.sort_by(|a, b| a.name.cmp(&b.name));
        hard_evidence_slots.sort_by(|a, b| a.name.cmp(&b.name));
        let mut names = BTreeSet::new();
        for slot in &dynamic_potentials {
            if slot.name.is_empty() || !names.insert(slot.name.clone()) {
                return Err(ExactInferenceError::DuplicateSlot {
                    name: slot.name.clone(),
                });
            }
            graph.validate_scope(&slot.scope)?;
        }
        for slot in &hard_evidence_slots {
            if slot.name.is_empty() || !names.insert(slot.name.clone()) {
                return Err(ExactInferenceError::DuplicateSlot {
                    name: slot.name.clone(),
                });
            }
            if slot.variable >= graph.variable_count() {
                return Err(ExactInferenceError::InvalidScope);
            }
        }

        let static_hard = graph.hard_factors.clone();
        let static_potentials = graph.potentials.clone();
        let anchors = retained
            .iter()
            .map(|v| {
                ExactFactor::neutral(
                    vec![*v],
                    vec![graph.cardinalities[*v]],
                    format!("query-anchor-{v}"),
                )
            })
            .collect::<ExactResult<Vec<_>>>()?;

        let mut input_scopes = Vec::new();
        let mut input_kinds = Vec::new();
        for (i, factor) in static_hard.iter().enumerate() {
            input_scopes.push(factor.scope.clone());
            input_kinds.push(InputKind::Hard(i));
        }
        for (i, factor) in static_potentials.iter().enumerate() {
            input_scopes.push(factor.scope.clone());
            input_kinds.push(InputKind::Potential(i));
        }
        for (i, slot) in dynamic_potentials.iter().enumerate() {
            input_scopes.push(slot.scope.clone());
            input_kinds.push(InputKind::DynamicPotential(i));
        }
        for (i, slot) in hard_evidence_slots.iter().enumerate() {
            input_scopes.push(vec![slot.variable]);
            input_kinds.push(InputKind::HardEvidence(i));
        }
        for (i, anchor) in anchors.iter().enumerate() {
            input_scopes.push(anchor.scope.clone());
            input_kinds.push(InputKind::Anchor(i));
        }

        let hidden: Vec<usize> = (0..graph.variable_count())
            .filter(|v| !retained_set.contains(v))
            .collect();
        let elimination_order = match order {
            ExactEliminationOrder::Natural => hidden.clone(),
            ExactEliminationOrder::Reverse => hidden.iter().rev().copied().collect(),
            ExactEliminationOrder::MinFill => {
                min_fill_order(&input_scopes, &hidden, graph.variable_count())
            }
        };

        let mut active: BTreeMap<usize, Vec<usize>> = input_scopes
            .iter()
            .enumerate()
            .map(|(id, scope)| (id, scope.clone()))
            .collect();
        let mut steps = Vec::with_capacity(elimination_order.len());
        let mut all_scopes = input_scopes.clone();
        let mut peak_factor_entries = checked_entries(&retained_cardinalities)?;
        let mut peak_scope_variables = retained.len();
        if peak_factor_entries > max_factor_entries {
            return Err(ExactInferenceError::ResourceLimit {
                required_entries: peak_factor_entries,
                limit: max_factor_entries,
            });
        }

        for variable in &elimination_order {
            let input_ids: Vec<usize> = active
                .iter()
                .filter_map(|(id, scope)| {
                    if scope.binary_search(variable).is_ok() {
                        Some(*id)
                    } else {
                        None
                    }
                })
                .collect();
            let (union_scope, output_scope, free_variable, entries) = if input_ids.is_empty() {
                (Vec::new(), Vec::new(), true, 1usize)
            } else {
                let union: BTreeSet<usize> = input_ids
                    .iter()
                    .flat_map(|id| active.get(id).into_iter().flat_map(|s| s.iter().copied()))
                    .collect();
                let union_scope: Vec<usize> = union.into_iter().collect();
                let union_cards: Vec<usize> = union_scope
                    .iter()
                    .map(|v| graph.cardinalities[*v])
                    .collect();
                let entries = checked_entries(&union_cards)?;
                if entries > max_factor_entries {
                    return Err(ExactInferenceError::ResourceLimit {
                        required_entries: entries,
                        limit: max_factor_entries,
                    });
                }
                let output_scope: Vec<usize> = union_scope
                    .iter()
                    .copied()
                    .filter(|v| v != variable)
                    .collect();
                let output_cards: Vec<usize> = output_scope
                    .iter()
                    .map(|v| graph.cardinalities[*v])
                    .collect();
                let output_entries = checked_entries(&output_cards)?;
                if output_entries > max_factor_entries {
                    return Err(ExactInferenceError::ResourceLimit {
                        required_entries: output_entries,
                        limit: max_factor_entries,
                    });
                }
                (union_scope, output_scope, false, entries)
            };
            let output_id = all_scopes.len();
            for id in &input_ids {
                active.remove(id);
            }
            active.insert(output_id, output_scope.clone());
            all_scopes.push(output_scope.clone());
            peak_factor_entries = peak_factor_entries.max(entries);
            peak_scope_variables = peak_scope_variables.max(union_scope.len());
            steps.push(EliminationStep {
                variable: *variable,
                input_ids,
                union_scope,
                output_scope,
                output_id,
                free_variable,
            });
        }

        let final_ids: Vec<usize> = active.keys().copied().collect();
        let final_scope_set: BTreeSet<usize> =
            active.values().flat_map(|s| s.iter().copied()).collect();
        let final_scope: Vec<usize> = final_scope_set.into_iter().collect();
        if final_scope != retained {
            return Err(ExactInferenceError::InternalPlanMismatch);
        }
        let step_count = steps.len();

        Ok(Self {
            cardinalities: graph.cardinalities.clone(),
            retained,
            retained_cardinalities,
            dynamic_potentials,
            hard_evidence_slots,
            static_hard,
            static_potentials,
            anchors,
            input_kinds,
            all_scopes,
            steps,
            final_ids,
            final_scope,
            elimination_order,
            max_factor_entries,
            peak_factor_entries,
            peak_scope_variables,
            hard_cache: PassCache::new(step_count),
            weighted_cache: PassCache::new(step_count),
            evaluation_count: 0,
        })
    }

    pub fn elimination_order(&self) -> &[usize] {
        &self.elimination_order
    }
    pub fn peak_factor_entries(&self) -> usize {
        self.peak_factor_entries
    }
    pub fn peak_scope_variables(&self) -> usize {
        self.peak_scope_variables
    }
    pub fn evaluation_count(&self) -> usize {
        self.evaluation_count
    }
    pub fn retained_variables(&self) -> &[usize] {
        &self.retained
    }

    fn build_inputs(
        &self,
        context: &ExactInferenceContext,
    ) -> ExactResult<(Vec<Vec<f64>>, Vec<Vec<f64>>)> {
        if context.potentials.len() != self.dynamic_potentials.len()
            || self
                .dynamic_potentials
                .iter()
                .any(|s| !context.potentials.contains_key(&s.name))
        {
            return Err(ExactInferenceError::InvalidContext {
                reason: "dynamic potential slot names do not match the compiled plan",
            });
        }
        if context.hard_evidence.len() != self.hard_evidence_slots.len()
            || self
                .hard_evidence_slots
                .iter()
                .any(|s| !context.hard_evidence.contains_key(&s.name))
        {
            return Err(ExactInferenceError::InvalidContext {
                reason: "hard evidence slot names do not match the compiled plan",
            });
        }

        let mut dynamic_logs = Vec::with_capacity(self.dynamic_potentials.len());
        for slot in &self.dynamic_potentials {
            let weights =
                context
                    .potentials
                    .get(&slot.name)
                    .ok_or(ExactInferenceError::InvalidContext {
                        reason: "missing dynamic potential",
                    })?;
            let cards: Vec<usize> = slot.scope.iter().map(|v| self.cardinalities[*v]).collect();
            let expected = checked_entries(&cards)?;
            if weights.len() != expected || weights.iter().any(|v| !v.is_finite() || *v < 0.0) {
                return Err(ExactInferenceError::InvalidContext {
                    reason: "dynamic potential has invalid length or weight",
                });
            }
            dynamic_logs.push(
                weights
                    .iter()
                    .map(|v| if *v == 0.0 { f64::NEG_INFINITY } else { v.ln() })
                    .collect::<Vec<_>>(),
            );
        }

        let mut evidence_logs = Vec::with_capacity(self.hard_evidence_slots.len());
        for slot in &self.hard_evidence_slots {
            let observed = context.hard_evidence.get(&slot.name).ok_or(
                ExactInferenceError::InvalidContext {
                    reason: "missing hard evidence",
                },
            )?;
            let card = self.cardinalities[slot.variable];
            if observed.as_ref().map(|s| *s >= card).unwrap_or(false) {
                return Err(ExactInferenceError::InvalidContext {
                    reason: "observed state is out of range",
                });
            }
            let mut table = vec![0.0; card];
            if let Some(state) = observed {
                table.fill(f64::NEG_INFINITY);
                table[*state] = 0.0;
            }
            evidence_logs.push(table);
        }

        let mut hard_inputs = Vec::with_capacity(self.input_kinds.len());
        let mut weighted_inputs = Vec::with_capacity(self.input_kinds.len());
        for (position, kind) in self.input_kinds.iter().enumerate() {
            match *kind {
                InputKind::Hard(i) => {
                    let v = self.static_hard[i].log_values.clone();
                    hard_inputs.push(v.clone());
                    weighted_inputs.push(v);
                }
                InputKind::Potential(i) => {
                    let len = self.static_potentials[i].log_values.len();
                    hard_inputs.push(vec![0.0; len]);
                    weighted_inputs.push(self.static_potentials[i].log_values.clone());
                }
                InputKind::DynamicPotential(i) => {
                    let len = checked_entries(
                        &self.dynamic_potentials[i]
                            .scope
                            .iter()
                            .map(|v| self.cardinalities[*v])
                            .collect::<Vec<_>>(),
                    )?;
                    hard_inputs.push(vec![0.0; len]);
                    weighted_inputs.push(dynamic_logs[i].clone());
                }
                InputKind::HardEvidence(i) => {
                    hard_inputs.push(evidence_logs[i].clone());
                    weighted_inputs.push(evidence_logs[i].clone());
                }
                InputKind::Anchor(i) => {
                    let v = self.anchors[i].log_values.clone();
                    hard_inputs.push(v.clone());
                    weighted_inputs.push(v);
                }
            }
            if hard_inputs[position].len() != weighted_inputs[position].len() {
                return Err(ExactInferenceError::InternalPlanMismatch);
            }
        }
        Ok((hard_inputs, weighted_inputs))
    }

    /// Evaluate a context, reusing cached bucket outputs whose dependencies
    /// have not changed. Hard evidence changes invalidate both passes;
    /// soft-potential changes invalidate only downstream weighted buckets.
    pub fn evaluate(
        &mut self,
        context: &ExactInferenceContext,
    ) -> ExactResult<ExactProjectionResult> {
        self.evaluate_with_budget(context, self.max_factor_entries)
    }

    pub fn evaluate_with_budget(
        &mut self,
        context: &ExactInferenceContext,
        max_factor_entries: usize,
    ) -> ExactResult<ExactProjectionResult> {
        if max_factor_entries < self.peak_factor_entries {
            return Err(ExactInferenceError::ResourceLimit {
                required_entries: self.peak_factor_entries,
                limit: max_factor_entries,
            });
        }
        let (hard_inputs, weighted_inputs) = self.build_inputs(context)?;
        let (hard_log_counts, hard_recomputed) = execute_pass(
            &self.cardinalities,
            &self.all_scopes,
            &self.steps,
            &self.final_ids,
            &self.final_scope,
            &self.retained_cardinalities,
            &hard_inputs,
            &mut self.hard_cache,
            max_factor_entries,
        )?;
        let (log_masses, weighted_recomputed) = execute_pass(
            &self.cardinalities,
            &self.all_scopes,
            &self.steps,
            &self.final_ids,
            &self.final_scope,
            &self.retained_cardinalities,
            &weighted_inputs,
            &mut self.weighted_cache,
            max_factor_entries,
        )?;

        let hard_support: Vec<bool> = hard_log_counts.iter().map(|x| x.is_finite()).collect();
        let hard_feasible_assignments = hard_support.iter().filter(|x| **x).count();
        let prior_zero_but_hard_feasible = hard_support
            .iter()
            .zip(&log_masses)
            .filter(|(hard, mass)| **hard && !mass.is_finite())
            .count();
        let log_normalizer = log_sum_exp(&log_masses);
        let mut probabilities = vec![0.0; log_masses.len()];
        if log_normalizer.is_finite() {
            for (i, mass) in log_masses.iter().enumerate() {
                if mass.is_finite() {
                    probabilities[i] = (mass - log_normalizer).exp();
                }
            }
        }
        let status = if hard_feasible_assignments == 0 {
            ExactInferenceStatus::InfeasibleHardSupport
        } else if !log_normalizer.is_finite() {
            ExactInferenceStatus::ZeroPriorMassOnHardSupport
        } else {
            ExactInferenceStatus::Exact
        };
        self.evaluation_count += 1;
        Ok(ExactProjectionResult {
            retained_variables: self.retained.clone(),
            retained_cardinalities: self.retained_cardinalities.clone(),
            hard_log_completion_counts: hard_log_counts,
            hard_support,
            log_weighted_masses: log_masses,
            conditional_probabilities: probabilities,
            log_normalizer,
            hard_feasible_assignments,
            prior_zero_but_hard_feasible,
            status,
            hard_buckets_recomputed: hard_recomputed,
            weighted_buckets_recomputed: weighted_recomputed,
            total_buckets: self.steps.len(),
        })
    }
}

fn execute_pass(
    variable_cards: &[usize],
    all_scopes: &[Vec<usize>],
    steps: &[EliminationStep],
    final_ids: &[usize],
    final_scope: &[usize],
    retained_cards: &[usize],
    inputs: &[Vec<f64>],
    cache: &mut PassCache,
    max_entries: usize,
) -> ExactResult<(Vec<f64>, usize)> {
    let mut dirty_inputs = vec![false; inputs.len()];
    if let Some(previous) = &cache.last_inputs {
        if previous.len() != inputs.len() {
            return Err(ExactInferenceError::InternalPlanMismatch);
        }
        for i in 0..inputs.len() {
            dirty_inputs[i] = !same_table(&previous[i], &inputs[i]);
        }
    } else {
        dirty_inputs.fill(true);
    }

    let mut values: Vec<Option<Vec<f64>>> = vec![None; all_scopes.len()];
    let mut dirty: Vec<bool> = vec![false; all_scopes.len()];
    for (i, input) in inputs.iter().enumerate() {
        values[i] = Some(input.clone());
        dirty[i] = dirty_inputs[i];
    }

    let mut recomputed = 0usize;
    for (step_index, step) in steps.iter().enumerate() {
        let needs_update =
            cache.outputs[step_index].is_none() || step.input_ids.iter().any(|id| dirty[*id]);
        let output = if needs_update {
            let result = if step.free_variable {
                vec![(variable_cards[step.variable] as f64).ln()]
            } else {
                let union_cards: Vec<usize> = step
                    .union_scope
                    .iter()
                    .map(|v| variable_cards[*v])
                    .collect();
                let combined = combine_ids(
                    &values,
                    all_scopes,
                    &step.input_ids,
                    &step.union_scope,
                    &union_cards,
                    max_entries,
                )?;
                eliminate_from_table(
                    &combined,
                    &step.union_scope,
                    &step.output_scope,
                    step.variable,
                    variable_cards,
                    max_entries,
                )?
            };
            cache.outputs[step_index] = Some(result.clone());
            dirty[step.output_id] = true;
            recomputed += 1;
            result
        } else {
            dirty[step.output_id] = false;
            cache.outputs[step_index]
                .as_ref()
                .ok_or(ExactInferenceError::InternalPlanMismatch)?
                .clone()
        };
        values[step.output_id] = Some(output);
    }

    let result = combine_ids(
        &values,
        all_scopes,
        final_ids,
        final_scope,
        retained_cards,
        max_entries,
    )?;
    cache.last_inputs = Some(inputs.to_vec());
    Ok((result, recomputed))
}

fn combine_ids(
    values: &[Option<Vec<f64>>],
    scopes: &[Vec<usize>],
    ids: &[usize],
    union_scope: &[usize],
    union_cards: &[usize],
    max_entries: usize,
) -> ExactResult<Vec<f64>> {
    let entries = checked_entries(union_cards)?;
    if entries > max_entries {
        return Err(ExactInferenceError::ResourceLimit {
            required_entries: entries,
            limit: max_entries,
        });
    }
    if ids.is_empty() {
        return Ok(vec![0.0; entries]);
    }
    let mut output = vec![0.0; entries];
    for flat in 0..entries {
        let union_states = decode_index(flat, union_cards);
        let mut total = 0.0;
        for id in ids {
            let scope = scopes
                .get(*id)
                .ok_or(ExactInferenceError::InternalPlanMismatch)?;
            let table = values
                .get(*id)
                .and_then(|v| v.as_ref())
                .ok_or(ExactInferenceError::InternalPlanMismatch)?;
            let mut factor_index = 0usize;
            for variable in scope {
                let pos = union_scope
                    .binary_search(variable)
                    .map_err(|_| ExactInferenceError::InternalPlanMismatch)?;
                factor_index = factor_index * union_cards[pos] + union_states[pos];
            }
            let value = *table
                .get(factor_index)
                .ok_or(ExactInferenceError::InternalPlanMismatch)?;
            if value == f64::NEG_INFINITY {
                total = f64::NEG_INFINITY;
                break;
            }
            total += value;
            if !total.is_finite() {
                return Err(ExactInferenceError::InvalidFactorValue);
            }
        }
        output[flat] = total;
    }
    Ok(output)
}

fn eliminate_from_table(
    combined: &[f64],
    union_scope: &[usize],
    output_scope: &[usize],
    variable: usize,
    variable_cards: &[usize],
    max_entries: usize,
) -> ExactResult<Vec<f64>> {
    let union_cards: Vec<usize> = union_scope.iter().map(|v| variable_cards[*v]).collect();
    let output_cards: Vec<usize> = output_scope.iter().map(|v| variable_cards[*v]).collect();
    let output_entries = checked_entries(&output_cards)?;
    if output_entries > max_entries {
        return Err(ExactInferenceError::ResourceLimit {
            required_entries: output_entries,
            limit: max_entries,
        });
    }
    let variable_position = union_scope
        .binary_search(&variable)
        .map_err(|_| ExactInferenceError::InternalPlanMismatch)?;
    let mut output = vec![f64::NEG_INFINITY; output_entries];
    for flat in 0..output_entries {
        let output_states = decode_index(flat, &output_cards);
        let mut union_states = vec![0usize; union_scope.len()];
        let mut j = 0usize;
        for (i, scoped_variable) in union_scope.iter().enumerate() {
            if *scoped_variable != variable {
                union_states[i] = output_states[j];
                j += 1;
            }
        }
        let mut sum = f64::NEG_INFINITY;
        for state in 0..variable_cards[variable] {
            union_states[variable_position] = state;
            let mut index = 0usize;
            for (i, state_value) in union_states.iter().enumerate() {
                index = index * union_cards[i] + *state_value;
            }
            sum = log_add_exp(
                sum,
                *combined
                    .get(index)
                    .ok_or(ExactInferenceError::InternalPlanMismatch)?,
            );
        }
        output[flat] = sum;
    }
    Ok(output)
}

fn min_fill_order(scopes: &[Vec<usize>], eliminate: &[usize], variable_count: usize) -> Vec<usize> {
    let mut adjacency = vec![BTreeSet::<usize>::new(); variable_count];
    for scope in scopes {
        for i in 0..scope.len() {
            for j in (i + 1)..scope.len() {
                adjacency[scope[i]].insert(scope[j]);
                adjacency[scope[j]].insert(scope[i]);
            }
        }
    }
    let mut active = vec![true; variable_count];
    let mut remaining: BTreeSet<usize> = eliminate.iter().copied().collect();
    let mut order = Vec::with_capacity(eliminate.len());
    while !remaining.is_empty() {
        let mut best: Option<(usize, usize, usize)> = None;
        for variable in &remaining {
            let neighbors: Vec<usize> = adjacency[*variable]
                .iter()
                .copied()
                .filter(|v| active[*v])
                .collect();
            let mut missing = 0usize;
            for i in 0..neighbors.len() {
                for j in (i + 1)..neighbors.len() {
                    if !adjacency[neighbors[i]].contains(&neighbors[j]) {
                        missing += 1;
                    }
                }
            }
            let score = (missing, neighbors.len(), *variable);
            if best.map(|b| score < b).unwrap_or(true) {
                best = Some(score);
            }
        }
        let chosen = best.expect("remaining is nonempty").2;
        let neighbors: Vec<usize> = adjacency[chosen]
            .iter()
            .copied()
            .filter(|v| active[*v])
            .collect();
        for i in 0..neighbors.len() {
            for j in (i + 1)..neighbors.len() {
                adjacency[neighbors[i]].insert(neighbors[j]);
                adjacency[neighbors[j]].insert(neighbors[i]);
            }
        }
        active[chosen] = false;
        for neighbor in &neighbors {
            adjacency[*neighbor].remove(&chosen);
        }
        remaining.remove(&chosen);
        order.push(chosen);
    }
    order
}

#[cfg(test)]
mod tests {
    use super::*;

    fn two_variable_graph() -> ExactFactorGraph {
        let mut graph = ExactFactorGraph::new(vec![2, 2]).unwrap();
        graph
            .add_potential(vec![0], vec![0.5, 0.5], "prior-x")
            .unwrap();
        graph
            .add_potential(vec![1], vec![0.5, 0.5], "prior-y")
            .unwrap();
        graph
            .add_potential(vec![0, 1], vec![1.0, 1.0, 1.0, 5.0], "correlation")
            .unwrap();
        graph
    }

    #[test]
    fn exact_joint_matches_analytic_correlated_distribution() {
        let graph = two_variable_graph();
        let mut plan = ExactQueryPlan::compile(
            &graph,
            &[0, 1],
            vec![],
            vec![],
            ExactEliminationOrder::MinFill,
            64,
        )
        .unwrap();
        let result = plan.evaluate(&ExactInferenceContext::default()).unwrap();
        let expected = [0.125, 0.125, 0.125, 0.625];
        for (actual, expected) in result.conditional_probabilities.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-12);
        }
        assert_eq!(result.status, ExactInferenceStatus::Exact);
    }

    #[test]
    fn hard_evidence_changes_support_but_soft_evidence_does_not() {
        let graph = two_variable_graph();
        let mut plan = ExactQueryPlan::compile(
            &graph,
            &[0, 1],
            vec![DynamicPotentialSlot {
                name: "likelihood".into(),
                scope: vec![0],
            }],
            vec![HardEvidenceSlot {
                name: "observation".into(),
                variable: 1,
            }],
            ExactEliminationOrder::MinFill,
            64,
        )
        .unwrap();
        let mut context = ExactInferenceContext::default();
        context
            .potentials
            .insert("likelihood".into(), vec![1.0, 0.0]);
        context.hard_evidence.insert("observation".into(), None);
        let first = plan.evaluate(&context).unwrap();
        assert_eq!(first.hard_support, vec![true, true, true, true]);
        assert_eq!(first.conditional_probabilities[2], 0.0);
        assert_eq!(first.conditional_probabilities[3], 0.0);
        context
            .potentials
            .insert("likelihood".into(), vec![0.0, 1.0]);
        let soft_changed = plan.evaluate(&context).unwrap();
        assert_eq!(soft_changed.hard_support, first.hard_support);
        context.hard_evidence.insert("observation".into(), Some(1));
        let observed = plan.evaluate(&context).unwrap();
        assert_eq!(observed.hard_support, vec![false, true, false, true]);
        assert_eq!(observed.hard_feasible_assignments, 2);
    }

    #[test]
    fn repeated_context_reuses_all_bucket_outputs() {
        let graph = two_variable_graph();
        let mut plan = ExactQueryPlan::compile(
            &graph,
            &[0],
            vec![],
            vec![],
            ExactEliminationOrder::MinFill,
            64,
        )
        .unwrap();
        let context = ExactInferenceContext::default();
        let first = plan.evaluate(&context).unwrap();
        let second = plan.evaluate(&context).unwrap();
        assert_eq!(first.weighted_buckets_recomputed, first.total_buckets);
        assert_eq!(second.weighted_buckets_recomputed, 0);
        assert_eq!(second.hard_buckets_recomputed, 0);
    }

    #[test]
    fn changing_one_dynamic_factor_invalidates_only_dependent_buckets() {
        let mut graph = ExactFactorGraph::new(vec![2, 2, 2, 2]).unwrap();
        graph
            .add_potential(vec![0, 1], vec![1.0, 0.7, 0.8, 1.2], "f01")
            .unwrap();
        graph
            .add_potential(vec![1, 2], vec![1.0, 0.6, 0.9, 1.4], "f12")
            .unwrap();
        graph
            .add_potential(vec![2, 3], vec![1.0, 0.5, 0.8, 1.5], "f23")
            .unwrap();
        let mut plan = ExactQueryPlan::compile(
            &graph,
            &[0],
            vec![DynamicPotentialSlot {
                name: "context".into(),
                scope: vec![2],
            }],
            vec![],
            ExactEliminationOrder::Natural,
            64,
        )
        .unwrap();
        let mut context = ExactInferenceContext::default();
        context.potentials.insert("context".into(), vec![1.0, 1.0]);
        let _ = plan.evaluate(&context).unwrap();
        context.potentials.insert("context".into(), vec![1.0, 2.0]);
        let changed = plan.evaluate(&context).unwrap();
        assert_eq!(changed.hard_buckets_recomputed, 0);
        assert!(changed.weighted_buckets_recomputed > 0);
        assert!(changed.weighted_buckets_recomputed < changed.total_buckets);

        // The incrementally updated result must equal a fully fresh plan.
        let mut fresh_plan = ExactQueryPlan::compile(
            &graph,
            &[0],
            vec![DynamicPotentialSlot {
                name: "context".into(),
                scope: vec![2],
            }],
            vec![],
            ExactEliminationOrder::Natural,
            64,
        )
        .unwrap();
        let fresh = fresh_plan.evaluate(&context).unwrap();
        assert_eq!(changed.hard_support, fresh.hard_support);
        for (cached, full) in changed
            .log_weighted_masses
            .iter()
            .zip(fresh.log_weighted_masses.iter())
        {
            if cached.is_finite() || full.is_finite() {
                assert!((*cached - *full).abs() < 1e-12);
            } else {
                assert_eq!(*cached, *full);
            }
        }
        for (cached, full) in changed
            .conditional_probabilities
            .iter()
            .zip(fresh.conditional_probabilities.iter())
        {
            assert!((*cached - *full).abs() < 1e-12);
        }
    }

    #[test]
    fn zero_weight_is_distinct_from_hard_infeasibility() {
        let mut graph = ExactFactorGraph::new(vec![2]).unwrap();
        graph
            .add_hard_factor(vec![0], vec![false, true], "must-be-one")
            .unwrap();
        graph
            .add_potential(vec![0], vec![1.0, 0.0], "zero-on-feasible-state")
            .unwrap();
        let mut plan = ExactQueryPlan::compile(
            &graph,
            &[0],
            vec![],
            vec![],
            ExactEliminationOrder::MinFill,
            8,
        )
        .unwrap();
        let result = plan.evaluate(&ExactInferenceContext::default()).unwrap();
        assert_eq!(result.hard_support, vec![false, true]);
        assert_eq!(
            result.status,
            ExactInferenceStatus::ZeroPriorMassOnHardSupport
        );
        assert_eq!(result.conditional_probabilities, vec![0.0, 0.0]);
    }

    #[test]
    fn ternary_variable_and_hidden_completion_count_are_exact() {
        let graph = ExactFactorGraph::new(vec![3, 2]).unwrap();
        let mut plan = ExactQueryPlan::compile(
            &graph,
            &[0],
            vec![],
            vec![],
            ExactEliminationOrder::MinFill,
            16,
        )
        .unwrap();
        let result = plan.evaluate(&ExactInferenceContext::default()).unwrap();
        assert_eq!(result.hard_feasible_assignments, 3);
        for count in &result.hard_log_completion_counts {
            assert!((*count - (2.0_f64).ln()).abs() < 1e-12);
        }
        for probability in &result.conditional_probabilities {
            assert!((*probability - 1.0 / 3.0).abs() < 1e-12);
        }
    }

    #[test]
    fn factor_and_query_budgets_fail_closed() {
        let graph = ExactFactorGraph::new(vec![2, 2, 2, 2]).unwrap();
        let err = ExactQueryPlan::compile(
            &graph,
            &[0, 1, 2, 3],
            vec![],
            vec![],
            ExactEliminationOrder::MinFill,
            8,
        )
        .unwrap_err();
        assert!(matches!(err, ExactInferenceError::ResourceLimit { .. }));
    }

    #[test]
    fn invalid_dynamic_context_is_rejected() {
        let graph = ExactFactorGraph::new(vec![2]).unwrap();
        let mut plan = ExactQueryPlan::compile(
            &graph,
            &[0],
            vec![DynamicPotentialSlot {
                name: "evidence".into(),
                scope: vec![0],
            }],
            vec![HardEvidenceSlot {
                name: "observed".into(),
                variable: 0,
            }],
            ExactEliminationOrder::MinFill,
            8,
        )
        .unwrap();
        let mut context = ExactInferenceContext::default();
        context
            .potentials
            .insert("evidence".into(), vec![1.0, -1.0]);
        context.hard_evidence.insert("observed".into(), None);
        assert!(matches!(
            plan.evaluate(&context),
            Err(ExactInferenceError::InvalidContext { .. })
        ));
    }

    #[test]
    fn exact_tree_marginals_match_existing_belief_propagation() {
        let mut graph = ExactFactorGraph::new(vec![2, 2]).unwrap();
        graph
            .add_potential(vec![0], vec![0.7, 0.3], "prior-a")
            .unwrap();
        graph
            .add_potential(vec![1], vec![0.4, 0.6], "prior-b")
            .unwrap();
        graph
            .add_potential(vec![0, 1], vec![3.0, 1.0, 1.0, 2.0], "coupling")
            .unwrap();

        let mut exact = ExactQueryPlan::compile(
            &graph,
            &[0, 1],
            vec![],
            vec![],
            ExactEliminationOrder::MinFill,
            64,
        )
        .unwrap();
        let exact = exact.evaluate(&ExactInferenceContext::default()).unwrap();

        let mut bp = crate::FactorGraph::new();
        let a = bp.add_variable("a", 2);
        let b = bp.add_variable("b", 2);
        bp.add_factor(&[a], vec![0.7, 0.3]);
        bp.add_factor(&[b], vec![0.4, 0.6]);
        bp.add_factor(&[a, b], vec![3.0, 1.0, 1.0, 2.0]);
        let bp_result = bp.run_bp(&crate::BPConfig::default());

        let joint = &exact.conditional_probabilities;
        let exact_a = [joint[0] + joint[1], joint[2] + joint[3]];
        let exact_b = [joint[0] + joint[2], joint[1] + joint[3]];
        for state in 0..2 {
            assert!((exact_a[state] - bp_result.beliefs[a][state]).abs() < 1e-10);
            assert!((exact_b[state] - bp_result.beliefs[b][state]).abs() < 1e-10);
        }
    }

    #[test]
    fn multicardinality_projection_matches_exhaustive_oracle_for_all_orders() {
        let mut graph = ExactFactorGraph::new(vec![2, 3, 2]).unwrap();
        // For x0=0, hidden x1 states 0/1 are feasible; for x0=1,
        // hidden x1 states 1/2 are feasible. x2 is unconstrained.
        graph
            .add_hard_factor(
                vec![0, 1],
                vec![true, true, false, false, true, true],
                "x0-x1-compatibility",
            )
            .unwrap();
        graph
            .add_potential(vec![1], vec![1.0, 2.0, 3.0], "x1-weight")
            .unwrap();
        graph
            .add_potential(
                vec![1, 2],
                vec![1.0, 0.5, 1.5, 2.0, 1.0, 0.25],
                "x1-x2-correlation",
            )
            .unwrap();

        let mut expected_counts = vec![0.0; 2];
        let mut expected_masses = vec![0.0; 2];
        for x0 in 0..2 {
            for x1 in 0..3 {
                for x2 in 0..2 {
                    let allowed = match x0 {
                        0 => x1 <= 1,
                        _ => x1 >= 1,
                    };
                    if allowed {
                        expected_counts[x0] += 1.0;
                        let pair = [1.0, 0.5, 1.5, 2.0, 1.0, 0.25][x1 * 2 + x2];
                        expected_masses[x0] += [1.0, 2.0, 3.0][x1] * pair;
                    }
                }
            }
        }
        let normalizer: f64 = expected_masses.iter().sum();
        let expected_probabilities = [
            expected_masses[0] / normalizer,
            expected_masses[1] / normalizer,
        ];

        for order in [
            ExactEliminationOrder::MinFill,
            ExactEliminationOrder::Natural,
            ExactEliminationOrder::Reverse,
        ] {
            let mut plan =
                ExactQueryPlan::compile(&graph, &[0], vec![], vec![], order, 64).unwrap();
            let result = plan.evaluate(&ExactInferenceContext::default()).unwrap();
            for x0 in 0..2 {
                assert!(
                    (result.hard_log_completion_counts[x0].exp() - expected_counts[x0]).abs()
                        < 1e-12
                );
                assert!(
                    (result.conditional_probabilities[x0] - expected_probabilities[x0]).abs()
                        < 1e-12
                );
            }
        }
    }

    #[test]
    fn hard_evidence_on_hidden_variable_invalidates_both_passes() {
        let graph = ExactFactorGraph::new(vec![2, 2]).unwrap();
        let mut plan = ExactQueryPlan::compile(
            &graph,
            &[0],
            vec![],
            vec![HardEvidenceSlot {
                name: "observed-hidden".into(),
                variable: 1,
            }],
            ExactEliminationOrder::Natural,
            16,
        )
        .unwrap();
        let mut context = ExactInferenceContext::default();
        context.hard_evidence.insert("observed-hidden".into(), None);
        let unobserved = plan.evaluate(&context).unwrap();
        assert_eq!(
            unobserved.hard_log_completion_counts,
            vec![(2.0_f64).ln(); 2]
        );

        context
            .hard_evidence
            .insert("observed-hidden".into(), Some(1));
        let observed = plan.evaluate(&context).unwrap();
        assert_eq!(observed.hard_log_completion_counts, vec![0.0, 0.0]);
        assert!(observed.hard_buckets_recomputed > 0);
        assert!(observed.weighted_buckets_recomputed > 0);
    }

    #[test]
    fn hidden_macro_regime_induces_economic_network_dependence() {
        // Z is a shared macro regime; employment and supplier resilience are
        // conditionally independent given Z but positively associated after Z
        // is marginalized out.
        let mut graph = ExactFactorGraph::new(vec![2, 2, 2]).unwrap();
        graph
            .add_potential(vec![0], vec![0.7, 0.3], "macro-regime-prior")
            .unwrap();
        graph
            .add_potential(
                vec![0, 1],
                vec![0.90, 0.10, 0.35, 0.65],
                "employment-given-regime",
            )
            .unwrap();
        graph
            .add_potential(
                vec![0, 2],
                vec![0.85, 0.15, 0.25, 0.75],
                "supplier-resilience-given-regime",
            )
            .unwrap();
        let mut plan = ExactQueryPlan::compile(
            &graph,
            &[1, 2],
            vec![],
            vec![],
            ExactEliminationOrder::MinFill,
            32,
        )
        .unwrap();
        let result = plan.evaluate(&ExactInferenceContext::default()).unwrap();
        let p_employment =
            result.conditional_probabilities[2] + result.conditional_probabilities[3];
        let p_supplier = result.conditional_probabilities[1] + result.conditional_probabilities[3];
        let p_joint = result.conditional_probabilities[3];
        let covariance = p_joint - p_employment * p_supplier;
        assert!(
            covariance > 0.05,
            "expected positive shared-regime covariance, got {covariance}"
        );
        assert!((result.conditional_probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn population_economy_markov_slice_matches_128_state_oracle() {
        // Variables: E0, S0, C0, Z, E1, S1, C1.
        // Each subsystem evolves conditionally on its own prior state and a
        // shared latent macro regime Z. Retain only next-period states.
        let mut graph = ExactFactorGraph::new(vec![2; 7]).unwrap();
        let initial_employment = [0.3, 0.7];
        let initial_supplier = [0.25, 0.75];
        let initial_credit = [0.45, 0.55];
        let macro_prior = [0.8, 0.2];
        for (variable, values) in [
            (0, initial_employment.as_slice()),
            (1, initial_supplier.as_slice()),
            (2, initial_credit.as_slice()),
            (3, macro_prior.as_slice()),
        ] {
            graph
                .add_potential(vec![variable], values.to_vec(), "initial-state")
                .unwrap();
        }

        // Scope order is (previous state, macro regime, next state).
        let employment = [0.8, 0.2, 0.95, 0.05, 0.1, 0.9, 0.4, 0.6];
        let supplier = [0.75, 0.25, 0.9, 0.1, 0.1, 0.9, 0.35, 0.65];
        let credit = [0.7, 0.3, 0.85, 0.15, 0.15, 0.85, 0.45, 0.55];
        graph
            .add_potential(vec![0, 3, 4], employment.to_vec(), "employment-transition")
            .unwrap();
        graph
            .add_potential(vec![1, 3, 5], supplier.to_vec(), "supplier-transition")
            .unwrap();
        graph
            .add_potential(vec![2, 3, 6], credit.to_vec(), "credit-transition")
            .unwrap();

        let macro_scenario = [1.0, 2.0];
        let mut plan = ExactQueryPlan::compile(
            &graph,
            &[4, 5, 6],
            vec![DynamicPotentialSlot {
                name: "macro-scenario".into(),
                scope: vec![3],
            }],
            vec![],
            ExactEliminationOrder::MinFill,
            128,
        )
        .unwrap();
        let mut context = ExactInferenceContext::default();
        context
            .potentials
            .insert("macro-scenario".into(), macro_scenario.to_vec());
        let actual = plan.evaluate(&context).unwrap();

        let mut expected_mass = [0.0_f64; 8];
        for e0 in 0..2 {
            for s0 in 0..2 {
                for c0 in 0..2 {
                    for z in 0..2 {
                        for e1 in 0..2 {
                            for s1 in 0..2 {
                                for c1 in 0..2 {
                                    let initial = initial_employment[e0]
                                        * initial_supplier[s0]
                                        * initial_credit[c0]
                                        * macro_prior[z]
                                        * macro_scenario[z];
                                    let transition = employment[e0 * 4 + z * 2 + e1]
                                        * supplier[s0 * 4 + z * 2 + s1]
                                        * credit[c0 * 4 + z * 2 + c1];
                                    let index = e1 * 4 + s1 * 2 + c1;
                                    expected_mass[index] += initial * transition;
                                }
                            }
                        }
                    }
                }
            }
        }
        let normalizer: f64 = expected_mass.iter().sum();
        for (index, mass) in expected_mass.iter().enumerate() {
            let expected = *mass / normalizer;
            assert!(
                (actual.conditional_probabilities[index] - expected).abs() < 1e-12,
                "next-state assignment {index}: actual={} expected={expected}",
                actual.conditional_probabilities[index]
            );
        }
        assert_eq!(actual.hard_feasible_assignments, 8);
        assert!((actual.conditional_probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn zero_variable_scalar_graph_is_valid() {
        let graph = ExactFactorGraph::new(vec![]).unwrap();
        let mut plan = ExactQueryPlan::compile(
            &graph,
            &[],
            vec![],
            vec![],
            ExactEliminationOrder::MinFill,
            1,
        )
        .unwrap();
        let result = plan.evaluate(&ExactInferenceContext::default()).unwrap();
        assert_eq!(result.hard_support, vec![true]);
        assert_eq!(result.conditional_probabilities, vec![1.0]);
    }
}
