// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
//! Small, exact Boolean-network semantics for regulatory-dynamics research.
//!
//! This module is deliberately a reference kernel, not a GRN-inference system.
//! It makes three choices explicit:
//!
//! - A node's local rule is a truth table over an ordered regulator list.
//! - Synchronous updates evaluate every rule against the same pre-step state.
//! - Sequential updates evaluate rules in a caller-supplied permutation, so
//!   later nodes observe earlier updates from the same sweep.
//!
//! Node index zero is the least-significant bit in a packed state code. For a
//! rule with regulators `[r0, r1, ...]`, regulator `rj` supplies bit `j` of
//! the truth-table index. The truth table is indexed in ordinary binary order.
//!
//! Exact attractor enumeration is intentionally limited to small networks.
//! Larger models should be passed to validated external methods (for example,
//! trap-space / succession-diagram tools) rather than silently extending an
//! exponential algorithm.

use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fmt;

/// Conservative cap for exact state-space enumeration in this reference core.
pub const EXACT_CENSUS_MAX_NODES: usize = 20;
/// Prevent accidental construction of enormous truth tables from one rule.
pub const MAX_REGULATORS_PER_RULE: usize = 16;

/// A deterministic local Boolean update rule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BooleanRule {
    regulators: Vec<usize>,
    truth_table: Vec<bool>,
}

impl BooleanRule {
    /// Construct a rule. `truth_table[index]` is the output for the binary
    /// assignment encoded by the ordered regulator list.
    pub fn new(
        regulators: Vec<usize>,
        truth_table: Vec<bool>,
    ) -> Result<Self, BooleanNetworkError> {
        if regulators.len() > MAX_REGULATORS_PER_RULE {
            return Err(BooleanNetworkError::TooManyRegulators {
                count: regulators.len(),
                limit: MAX_REGULATORS_PER_RULE,
            });
        }

        let mut seen = HashSet::with_capacity(regulators.len());
        for &regulator in &regulators {
            if !seen.insert(regulator) {
                return Err(BooleanNetworkError::DuplicateRegulator { regulator });
            }
        }

        let expected = 1usize << regulators.len();
        if truth_table.len() != expected {
            return Err(BooleanNetworkError::TruthTableLength {
                expected,
                actual: truth_table.len(),
            });
        }

        Ok(Self {
            regulators,
            truth_table,
        })
    }

    /// Ordered node indices that are read by this rule.
    pub fn regulators(&self) -> &[usize] {
        &self.regulators
    }

    /// Truth-table outputs in the exact order documented by `BooleanRule::new`.
    pub fn truth_table(&self) -> &[bool] {
        &self.truth_table
    }

    fn evaluate(&self, state: &[bool]) -> bool {
        let mut table_index = 0usize;
        for (bit, &regulator) in self.regulators.iter().enumerate() {
            if state[regulator] {
                table_index |= 1usize << bit;
            }
        }
        self.truth_table[table_index]
    }
}

/// A node clamp applied for one transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NodeClamp {
    pub node: usize,
    pub value: bool,
}

/// One attractor and the number of initial states in its synchronous basin.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Attractor {
    /// States in transition order. The first state is canonicalized to the
    /// numerically smallest packed state code; cycle direction is preserved.
    pub states: Vec<Vec<bool>>,
    pub basin_size: usize,
}

/// Exact synchronous attractor census for a small Boolean network.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttractorCensus {
    pub node_count: usize,
    pub total_states: usize,
    pub attractors: Vec<Attractor>,
}

/// Validation and resource-limit errors for `BooleanNetwork`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BooleanNetworkError {
    EmptyNetwork,
    NodeRuleCountMismatch { nodes: usize, rules: usize },
    EmptyNodeName { node: usize },
    DuplicateNodeName { name: String },
    TooManyRegulators { count: usize, limit: usize },
    DuplicateRegulator { regulator: usize },
    RegulatorOutOfRange { node: usize, regulator: usize, node_count: usize },
    TruthTableLength { expected: usize, actual: usize },
    StateLength { expected: usize, actual: usize },
    UpdateOrderLength { expected: usize, actual: usize },
    UpdateOrderIndexOutOfRange { node: usize, node_count: usize },
    DuplicateUpdateOrderIndex { node: usize },
    ClampNodeOutOfRange { node: usize, node_count: usize },
    DuplicateClamp { node: usize },
    ExactCensusTooLarge { nodes: usize, limit: usize },
}

impl fmt::Display for BooleanNetworkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyNetwork => write!(f, "Boolean network must contain at least one node"),
            Self::NodeRuleCountMismatch { nodes, rules } => {
                write!(f, "node/rule count mismatch: {nodes} nodes, {rules} rules")
            }
            Self::EmptyNodeName { node } => write!(f, "node {node} has an empty name"),
            Self::DuplicateNodeName { name } => write!(f, "duplicate node name: {name}"),
            Self::TooManyRegulators { count, limit } => {
                write!(f, "rule has {count} regulators; limit is {limit}")
            }
            Self::DuplicateRegulator { regulator } => {
                write!(f, "regulator index {regulator} occurs more than once")
            }
            Self::RegulatorOutOfRange { node, regulator, node_count } => write!(
                f,
                "rule for node {node} references regulator {regulator}, but network has {node_count} nodes"
            ),
            Self::TruthTableLength { expected, actual } => {
                write!(f, "truth table has {actual} entries; expected {expected}")
            }
            Self::StateLength { expected, actual } => {
                write!(f, "state has {actual} values; expected {expected}")
            }
            Self::UpdateOrderLength { expected, actual } => {
                write!(f, "update order has {actual} entries; expected {expected}")
            }
            Self::UpdateOrderIndexOutOfRange { node, node_count } => write!(
                f,
                "update order contains node {node}, but network has {node_count} nodes"
            ),
            Self::DuplicateUpdateOrderIndex { node } => {
                write!(f, "update order contains node {node} more than once")
            }
            Self::ClampNodeOutOfRange { node, node_count } => write!(
                f,
                "clamp references node {node}, but network has {node_count} nodes"
            ),
            Self::DuplicateClamp { node } => {
                write!(f, "node {node} has more than one clamp")
            }
            Self::ExactCensusTooLarge { nodes, limit } => write!(
                f,
                "exact attractor census requested for {nodes} nodes; configured limit is {limit}"
            ),
        }
    }
}

impl Error for BooleanNetworkError {}

/// A deterministic Boolean network with one local rule per node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BooleanNetwork {
    node_names: Vec<String>,
    rules: Vec<BooleanRule>,
}

impl BooleanNetwork {
    /// Build and validate a network. Rule order must match node order.
    pub fn new(
        node_names: Vec<String>,
        rules: Vec<BooleanRule>,
    ) -> Result<Self, BooleanNetworkError> {
        if node_names.is_empty() {
            return Err(BooleanNetworkError::EmptyNetwork);
        }
        if node_names.len() != rules.len() {
            return Err(BooleanNetworkError::NodeRuleCountMismatch {
                nodes: node_names.len(),
                rules: rules.len(),
            });
        }

        let mut seen_names = HashSet::with_capacity(node_names.len());
        for (node, name) in node_names.iter().enumerate() {
            if name.trim().is_empty() {
                return Err(BooleanNetworkError::EmptyNodeName { node });
            }
            if !seen_names.insert(name.clone()) {
                return Err(BooleanNetworkError::DuplicateNodeName {
                    name: name.clone(),
                });
            }
        }

        let node_count = node_names.len();
        for (node, rule) in rules.iter().enumerate() {
            for &regulator in rule.regulators() {
                if regulator >= node_count {
                    return Err(BooleanNetworkError::RegulatorOutOfRange {
                        node,
                        regulator,
                        node_count,
                    });
                }
            }
        }

        Ok(Self { node_names, rules })
    }

    pub fn node_count(&self) -> usize {
        self.node_names.len()
    }

    pub fn node_names(&self) -> &[String] {
        &self.node_names
    }

    pub fn rules(&self) -> &[BooleanRule] {
        &self.rules
    }

    /// Evaluate one synchronous transition: every rule reads the same
    /// pre-transition state.
    pub fn step_synchronous(
        &self,
        state: &[bool],
    ) -> Result<Vec<bool>, BooleanNetworkError> {
        self.step_synchronous_with_clamps(state, &[])
    }

    /// Synchronous transition with per-transition clamps. Clamped values are
    /// applied to the state read by every rule and to the returned next state.
    pub fn step_synchronous_with_clamps(
        &self,
        state: &[bool],
        clamps: &[NodeClamp],
    ) -> Result<Vec<bool>, BooleanNetworkError> {
        self.validate_state(state)?;
        let clamp_values = self.validate_clamps(clamps)?;
        let mut effective_state = state.to_vec();
        for (node, value) in clamp_values.iter().enumerate() {
            if let Some(value) = value {
                effective_state[node] = *value;
            }
        }

        Ok(self
            .rules
            .iter()
            .enumerate()
            .map(|(node, rule)| {
                clamp_values[node].unwrap_or_else(|| rule.evaluate(&effective_state))
            })
            .collect())
    }

    /// Evaluate one sequential sweep. Each node is updated exactly once in
    /// the supplied permutation; later rules observe earlier updates.
    pub fn step_sequential(
        &self,
        state: &[bool],
        order: &[usize],
    ) -> Result<Vec<bool>, BooleanNetworkError> {
        self.step_sequential_with_clamps(state, order, &[])
    }

    /// Sequential transition with per-transition clamps. Clamps are applied
    /// before the sweep and cannot be overwritten by a node's own rule.
    pub fn step_sequential_with_clamps(
        &self,
        state: &[bool],
        order: &[usize],
        clamps: &[NodeClamp],
    ) -> Result<Vec<bool>, BooleanNetworkError> {
        self.validate_state(state)?;
        self.validate_update_order(order)?;
        let clamp_values = self.validate_clamps(clamps)?;
        let mut next = state.to_vec();

        for (node, value) in clamp_values.iter().enumerate() {
            if let Some(value) = value {
                next[node] = *value;
            }
        }
        for &node in order {
            if clamp_values[node].is_none() {
                next[node] = self.rules[node].evaluate(&next);
            }
        }
        Ok(next)
    }

    /// Enumerate all synchronous attractors and basin sizes exactly.
    ///
    /// The algorithm enumerates all `2^N` initial states and is deliberately
    /// capped at `EXACT_CENSUS_MAX_NODES`. The caller may choose a lower cap
    /// for a stricter resource budget, but cannot raise this cap.
    pub fn exact_synchronous_attractors(
        &self,
        max_nodes: usize,
    ) -> Result<AttractorCensus, BooleanNetworkError> {
        let n = self.node_count();
        let limit = max_nodes.min(EXACT_CENSUS_MAX_NODES);
        if n > limit {
            return Err(BooleanNetworkError::ExactCensusTooLarge { nodes: n, limit });
        }

        let total_states = 1usize << n;
        let mut owner: Vec<Option<usize>> = vec![None; total_states];
        let mut cycles: Vec<Vec<usize>> = Vec::new();
        let mut basin_sizes: Vec<usize> = Vec::new();

        for start in 0..total_states {
            if let Some(attractor_id) = owner[start] {
                basin_sizes[attractor_id] += 1;
                continue;
            }

            let mut path: Vec<usize> = Vec::new();
            let mut local_positions: HashMap<usize, usize> = HashMap::new();
            let mut current = start;

            loop {
                if let Some(attractor_id) = owner[current] {
                    for &visited in &path {
                        owner[visited] = Some(attractor_id);
                    }
                    basin_sizes[attractor_id] += 1;
                    break;
                }

                if let Some(&cycle_start) = local_positions.get(&current) {
                    let attractor_id = cycles.len();
                    cycles.push(canonical_cycle(&path[cycle_start..]));
                    basin_sizes.push(1);
                    for &visited in &path {
                        owner[visited] = Some(attractor_id);
                    }
                    break;
                }

                local_positions.insert(current, path.len());
                path.push(current);
                let state = unpack_state(current, n);
                let next = self
                    .step_synchronous(&state)
                    .expect("unpacked state always has the network's node count");
                current = pack_state(&next);
            }
        }

        let mut indexed: Vec<(Vec<usize>, usize)> =
            cycles.into_iter().zip(basin_sizes).collect();
        indexed.sort_by(|left, right| left.0.cmp(&right.0));
        let attractors = indexed
            .into_iter()
            .map(|(cycle, basin_size)| Attractor {
                states: cycle.into_iter().map(|code| unpack_state(code, n)).collect(),
                basin_size,
            })
            .collect();

        Ok(AttractorCensus {
            node_count: n,
            total_states,
            attractors,
        })
    }

    fn validate_state(&self, state: &[bool]) -> Result<(), BooleanNetworkError> {
        if state.len() != self.node_count() {
            return Err(BooleanNetworkError::StateLength {
                expected: self.node_count(),
                actual: state.len(),
            });
        }
        Ok(())
    }

    fn validate_clamps(
        &self,
        clamps: &[NodeClamp],
    ) -> Result<Vec<Option<bool>>, BooleanNetworkError> {
        let mut values = vec![None; self.node_count()];
        for clamp in clamps {
            if clamp.node >= self.node_count() {
                return Err(BooleanNetworkError::ClampNodeOutOfRange {
                    node: clamp.node,
                    node_count: self.node_count(),
                });
            }
            if values[clamp.node].is_some() {
                return Err(BooleanNetworkError::DuplicateClamp { node: clamp.node });
            }
            values[clamp.node] = Some(clamp.value);
        }
        Ok(values)
    }

    fn validate_update_order(&self, order: &[usize]) -> Result<(), BooleanNetworkError> {
        if order.len() != self.node_count() {
            return Err(BooleanNetworkError::UpdateOrderLength {
                expected: self.node_count(),
                actual: order.len(),
            });
        }
        let mut seen = vec![false; self.node_count()];
        for &node in order {
            if node >= self.node_count() {
                return Err(BooleanNetworkError::UpdateOrderIndexOutOfRange {
                    node,
                    node_count: self.node_count(),
                });
            }
            if seen[node] {
                return Err(BooleanNetworkError::DuplicateUpdateOrderIndex { node });
            }
            seen[node] = true;
        }
        Ok(())
    }
}

fn pack_state(state: &[bool]) -> usize {
    state.iter().enumerate().fold(0usize, |code, (bit, value)| {
        if *value {
            code | (1usize << bit)
        } else {
            code
        }
    })
}

fn unpack_state(code: usize, node_count: usize) -> Vec<bool> {
    (0..node_count)
        .map(|bit| (code & (1usize << bit)) != 0)
        .collect()
}

fn canonical_cycle(cycle: &[usize]) -> Vec<usize> {
    if cycle.is_empty() {
        return Vec::new();
    }
    let mut smallest_position = 0;
    for position in 1..cycle.len() {
        if cycle[position] < cycle[smallest_position] {
            smallest_position = position;
        }
    }
    (0..cycle.len())
        .map(|offset| cycle[(smallest_position + offset) % cycle.len()])
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mutual_copy_network() -> BooleanNetwork {
        let a_from_b = BooleanRule::new(vec![1], vec![false, true]).unwrap();
        let b_from_a = BooleanRule::new(vec![0], vec![false, true]).unwrap();
        BooleanNetwork::new(vec!["A".into(), "B".into()], vec![a_from_b, b_from_a])
            .unwrap()
    }

    #[test]
    fn synchronous_update_reads_only_pre_step_state() {
        let network = mutual_copy_network();
        assert_eq!(
            network.step_synchronous(&[true, false]).unwrap(),
            vec![false, true]
        );
    }

    #[test]
    fn sequential_order_changes_the_transition() {
        let network = mutual_copy_network();
        assert_eq!(
            network.step_sequential(&[true, false], &[0, 1]).unwrap(),
            vec![false, false]
        );
        assert_eq!(
            network.step_sequential(&[true, false], &[1, 0]).unwrap(),
            vec![true, true]
        );
    }

    #[test]
    fn synchronous_attractor_census_reports_cycles_and_basins() {
        let network = mutual_copy_network();
        let census = network.exact_synchronous_attractors(20).unwrap();
        assert_eq!(census.total_states, 4);
        assert_eq!(census.attractors.len(), 3);
        let mut basin_sizes: Vec<usize> =
            census.attractors.iter().map(|attractor| attractor.basin_size).collect();
        basin_sizes.sort_unstable();
        assert_eq!(basin_sizes, vec![1, 1, 2]);
        assert_eq!(basin_sizes.iter().sum::<usize>(), census.total_states);
        assert!(census.attractors.iter().any(|attractor| attractor.states.len() == 2));
    }

    #[test]
    fn self_negating_rule_has_one_two_cycle() {
        let not_self = BooleanRule::new(vec![0], vec![true, false]).unwrap();
        let network = BooleanNetwork::new(vec!["A".into()], vec![not_self]).unwrap();
        let census = network.exact_synchronous_attractors(20).unwrap();
        assert_eq!(census.attractors.len(), 1);
        assert_eq!(census.attractors[0].states.len(), 2);
        assert_eq!(census.attractors[0].basin_size, 2);
    }

    #[test]
    fn clamp_is_visible_to_other_rules_and_returned_state() {
        let network = mutual_copy_network();
        let clamped = network
            .step_synchronous_with_clamps(
                &[false, false],
                &[NodeClamp { node: 0, value: true }],
            )
            .unwrap();
        assert_eq!(clamped, vec![true, true]);
    }

    #[test]
    fn clamp_cannot_be_overwritten_during_sequential_sweep() {
        let network = mutual_copy_network();
        let clamped = network
            .step_sequential_with_clamps(
                &[false, false],
                &[1, 0],
                &[NodeClamp { node: 0, value: true }],
            )
            .unwrap();
        assert!(clamped[0]);
        assert!(clamped[1]);
    }

    #[test]
    fn rejects_invalid_truth_table_length() {
        assert!(matches!(
            BooleanRule::new(vec![0, 1], vec![false, true]),
            Err(BooleanNetworkError::TruthTableLength { .. })
        ));
    }

    #[test]
    fn rejects_non_permutation_update_order_and_duplicate_clamps() {
        let network = mutual_copy_network();
        assert!(matches!(
            network.step_sequential(&[false, false], &[0, 0]),
            Err(BooleanNetworkError::DuplicateUpdateOrderIndex { node: 0 })
        ));
        assert!(matches!(
            network.step_synchronous_with_clamps(
                &[false, false],
                &[
                    NodeClamp { node: 0, value: false },
                    NodeClamp { node: 0, value: true }
                ]
            ),
            Err(BooleanNetworkError::DuplicateClamp { node: 0 })
        ));
    }

    #[test]
    fn rejects_exact_census_above_declared_limit() {
        let network = mutual_copy_network();
        assert!(matches!(
            network.exact_synchronous_attractors(1),
            Err(BooleanNetworkError::ExactCensusTooLarge { nodes: 2, limit: 1 })
        ));
    }
}
