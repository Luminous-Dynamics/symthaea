//! Profile-sampled Pareto extraction from an equality-saturated EML expression.
//!
//! egg's standard Extractor optimizes one scalar CostFunction at a time. This
//! module sweeps a declared set of scalar profiles, unions the selected
//! expressions with the original expression, and removes dominated candidates
//! from that sampled pool.
//!
//! This is not a complete Pareto extractor. The metrics are symbolic proxies
//! (AST size, transcendental operators, EML operators, and depth), not measured
//! runtime, memory, energy, numerical stability, or proof cost.

use std::collections::BTreeMap;

use egg::{AstDepth, CostFunction, Extractor, Id, Language, RecExpr};

use super::{EgraphSpikeError, SymbolLang, parse, rewrite_rules};

/// One scalar extraction profile used to sample a point from an e-class.
///
/// ast_node_weight must be positive to keep the cost function monotonic.
/// The other weights may be zero.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParetoCostProfile {
    pub name: String,
    pub ast_node_weight: u64,
    pub transcendental_operator_weight: u64,
    pub eml_operator_weight: u64,
}

impl ParetoCostProfile {
    pub fn new(
        name: impl Into<String>,
        ast_node_weight: u64,
        transcendental_operator_weight: u64,
        eml_operator_weight: u64,
    ) -> Result<Self, EgraphSpikeError> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(EgraphSpikeError::InvalidCostProfile(
                "profile name must not be empty".to_string(),
            ));
        }
        if ast_node_weight == 0 {
            return Err(EgraphSpikeError::InvalidCostProfile(
                "ast_node_weight must be greater than zero".to_string(),
            ));
        }
        Ok(Self {
            name,
            ast_node_weight,
            transcendental_operator_weight,
            eml_operator_weight,
        })
    }

    /// Favors compact syntax while assigning modest cost to non-EML functions.
    pub fn compact() -> Self {
        Self {
            name: "compact".to_string(),
            ast_node_weight: 10,
            transcendental_operator_weight: 1,
            eml_operator_weight: 2,
        }
    }

    /// Favors expressions represented in the EML operator basis.
    pub fn eml_native() -> Self {
        Self {
            name: "eml-native".to_string(),
            ast_node_weight: 1,
            transcendental_operator_weight: 100,
            eml_operator_weight: 1,
        }
    }
}

/// A symbolic cost vector for one extracted expression. All dimensions minimize.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpressionCostVector {
    pub ast_nodes: u64,
    pub transcendental_operators: u64,
    pub eml_operators: u64,
    pub ast_depth: u64,
}

impl ExpressionCostVector {
    fn dominates(&self, other: &Self) -> bool {
        let le_all = self.ast_nodes <= other.ast_nodes
            && self.transcendental_operators <= other.transcendental_operators
            && self.eml_operators <= other.eml_operators
            && self.ast_depth <= other.ast_depth;
        let lt_any = self.ast_nodes < other.ast_nodes
            || self.transcendental_operators < other.transcendental_operators
            || self.eml_operators < other.eml_operators
            || self.ast_depth < other.ast_depth;
        le_all && lt_any
    }
}

/// One candidate in the sampled nondominated set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParetoExpressionCandidate {
    pub expression: String,
    pub costs: ExpressionCostVector,
    /// Profiles that selected this expression; "input" marks the original term.
    pub selected_by_profiles: Vec<String>,
}

/// A sampled Pareto set produced by a finite sweep of scalar extraction profiles.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParetoExtractionReport {
    pub frontier: Vec<ParetoExpressionCandidate>,
    /// Complete finite pool sampled by this profile sweep, including dominated terms.
    pub sampled_candidates: Vec<ParetoExpressionCandidate>,
    /// Number of distinct expressions sampled before dominance filtering.
    pub sampled_candidate_count: usize,
    pub profiles: Vec<String>,
    /// Exact caller-supplied scalar weights, retained for reproducibility.
    pub profile_specs: Vec<ParetoCostProfile>,
    /// Number of equality-saturation iterations actually completed.
    pub saturation_iterations_completed: usize,
    /// Debug-formatted egg Runner stop reason (for example, Saturated or IterationLimit).
    pub saturation_stop_reason: String,
    /// Always false: a finite scalar-profile sweep cannot guarantee every
    /// nondominated expression in the e-class was sampled.
    pub frontier_is_complete: bool,
    pub saturation_iter_limit: usize,
}

#[derive(Debug, Clone)]
struct ProfileCost(ParetoCostProfile);

impl CostFunction<SymbolLang> for ProfileCost {
    type Cost = u64;

    fn cost<C>(&mut self, enode: &SymbolLang, mut costs: C) -> Self::Cost
    where
        C: FnMut(Id) -> Self::Cost,
    {
        let mut local = self.0.ast_node_weight;
        if is_transcendental(enode) {
            local = local.saturating_add(self.0.transcendental_operator_weight);
        }
        if matches!(enode, SymbolLang::Eml(_)) {
            local = local.saturating_add(self.0.eml_operator_weight);
        }
        enode.fold(local, |sum, id| sum.saturating_add(costs(id)))
    }
}

fn is_transcendental(node: &SymbolLang) -> bool {
    matches!(
        node,
        SymbolLang::Exp(_) | SymbolLang::Ln(_) | SymbolLang::Sin(_) | SymbolLang::Sqrt(_)
    )
}

fn measure(expr: &RecExpr<SymbolLang>) -> ExpressionCostVector {
    let nodes = expr.as_ref();
    let transcendental_operators =
        nodes.iter().filter(|node| is_transcendental(node)).count() as u64;
    let eml_operators = nodes
        .iter()
        .filter(|node| matches!(node, SymbolLang::Eml(_)))
        .count() as u64;
    let ast_depth = AstDepth.cost_rec(expr) as u64;
    ExpressionCostVector {
        ast_nodes: nodes.len() as u64,
        transcendental_operators,
        eml_operators,
        ast_depth,
    }
}

fn insert_sample(
    samples: &mut BTreeMap<String, ParetoExpressionCandidate>,
    expr: RecExpr<SymbolLang>,
    selected_by: &str,
) {
    let expression = expr.to_string();
    let candidate =
        samples
            .entry(expression.clone())
            .or_insert_with(|| ParetoExpressionCandidate {
                expression,
                costs: measure(&expr),
                selected_by_profiles: Vec::new(),
            });
    if !candidate
        .selected_by_profiles
        .iter()
        .any(|name| name == selected_by)
    {
        candidate.selected_by_profiles.push(selected_by.to_string());
    }
}

/// Extract a profile-sampled Pareto set from the equality class of expr.
///
/// The candidate pool is the original expression plus one minimum-cost
/// representative per supplied scalar profile. Strictly dominated candidates
/// are removed. The returned frontier is explicitly incomplete because a
/// finite scalar-profile sweep can miss unsupported or non-convex Pareto points.
///
/// The rewrite rules define the equivalence relation. This function does not
/// independently prove the rules' mathematical soundness or domain assumptions.
pub fn extract_profiled_pareto(
    expr: &str,
    profiles: &[ParetoCostProfile],
    saturation_iter_limit: usize,
) -> Result<ParetoExtractionReport, EgraphSpikeError> {
    if profiles.is_empty() {
        return Err(EgraphSpikeError::InvalidCostProfile(
            "at least one extraction profile is required".to_string(),
        ));
    }
    if saturation_iter_limit == 0 {
        return Err(EgraphSpikeError::InvalidCostProfile(
            "saturation_iter_limit must be greater than zero".to_string(),
        ));
    }

    let mut seen_names = std::collections::BTreeMap::new();
    for profile in profiles {
        if profile.name.trim().is_empty() || profile.ast_node_weight == 0 {
            return Err(EgraphSpikeError::InvalidCostProfile(format!(
                "invalid profile '{}': name must be nonempty and ast_node_weight positive",
                profile.name
            )));
        }
        if seen_names.insert(profile.name.clone(), ()).is_some() {
            return Err(EgraphSpikeError::InvalidCostProfile(format!(
                "duplicate profile name '{}'",
                profile.name
            )));
        }
    }

    let original = parse(expr)?;
    let mut egraph = egg::EGraph::<SymbolLang, ()>::default();
    let root = egraph.add_expr(&original);
    let runner = egg::Runner::default()
        .with_egraph(egraph)
        .with_iter_limit(saturation_iter_limit)
        .run(&rewrite_rules());
    let root = runner.egraph.find(root);

    let mut samples = BTreeMap::new();
    insert_sample(&mut samples, original, "input");

    for profile in profiles {
        let extractor = Extractor::new(&runner.egraph, ProfileCost(profile.clone()));
        let (_scalar_cost, best) = extractor.find_best(root);
        insert_sample(&mut samples, best, &profile.name);
    }

    let sampled_candidates: Vec<_> = samples.into_values().collect();
    let sampled_candidate_count = sampled_candidates.len();
    let mut frontier: Vec<_> = sampled_candidates
        .iter()
        .filter(|candidate| {
            !sampled_candidates.iter().any(|other| {
                other.expression != candidate.expression && other.costs.dominates(&candidate.costs)
            })
        })
        .cloned()
        .collect();

    frontier.sort_by(|left, right| {
        left.costs
            .ast_nodes
            .cmp(&right.costs.ast_nodes)
            .then(
                left.costs
                    .transcendental_operators
                    .cmp(&right.costs.transcendental_operators),
            )
            .then(left.costs.eml_operators.cmp(&right.costs.eml_operators))
            .then(left.costs.ast_depth.cmp(&right.costs.ast_depth))
            .then(left.expression.cmp(&right.expression))
    });

    Ok(ParetoExtractionReport {
        frontier,
        sampled_candidates,
        sampled_candidate_count,
        profiles: profiles
            .iter()
            .map(|profile| profile.name.clone())
            .collect(),
        profile_specs: profiles.to_vec(),
        saturation_iterations_completed: runner.iterations.len(),
        saturation_stop_reason: format!("{:?}", runner.stop_reason),
        frontier_is_complete: false,
        saturation_iter_limit,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_compact_and_eml_native_tradeoff_for_logarithm() {
        let report = extract_profiled_pareto(
            "(ln x)",
            &[
                ParetoCostProfile::compact(),
                ParetoCostProfile::eml_native(),
            ],
            12,
        )
        .unwrap();

        assert_eq!(report.sampled_candidate_count, 2);
        assert_eq!(
            report.sampled_candidates.len(),
            report.sampled_candidate_count
        );
        assert_eq!(report.frontier.len(), 2);
        assert!(!report.frontier_is_complete);
        assert_eq!(
            report.profile_specs,
            vec![
                ParetoCostProfile::compact(),
                ParetoCostProfile::eml_native()
            ]
        );
        assert!(report.saturation_iterations_completed > 0);
        assert!(!report.saturation_stop_reason.is_empty());

        let compact = report
            .frontier
            .iter()
            .find(|candidate| candidate.costs.ast_nodes == 2)
            .expect("original compact logarithm must be retained");
        assert_eq!(compact.costs.transcendental_operators, 1);
        assert_eq!(compact.costs.eml_operators, 0);

        let eml_native = report
            .frontier
            .iter()
            .find(|candidate| candidate.costs.transcendental_operators == 0)
            .expect("EML-native expansion must be sampled");
        assert_eq!(eml_native.costs.eml_operators, 3);
        assert!(eml_native.costs.ast_nodes > compact.costs.ast_nodes);
    }

    #[test]
    fn sampled_pool_retains_dominated_input_for_auditing() {
        let report = extract_profiled_pareto(
            "(mul 1 x)",
            &[
                ParetoCostProfile::compact(),
                ParetoCostProfile::eml_native(),
            ],
            12,
        )
        .unwrap();

        assert_eq!(report.sampled_candidate_count, 2);
        assert_eq!(report.sampled_candidates.len(), 2);
        assert_eq!(report.frontier.len(), 1);
        assert_eq!(report.frontier[0].expression, "x");
        assert!(
            report
                .sampled_candidates
                .iter()
                .any(|candidate| candidate.expression == "(mul 1 x)")
        );
        assert!(!report.frontier_is_complete);
    }

    #[test]
    fn rejects_empty_profiles() {
        let error = extract_profiled_pareto("(ln x)", &[], 12).unwrap_err();
        assert!(matches!(error, EgraphSpikeError::InvalidCostProfile(_)));
    }

    #[test]
    fn rejects_zero_node_weight_and_duplicate_profile_names() {
        let invalid = ParetoCostProfile {
            name: "invalid".to_string(),
            ast_node_weight: 0,
            transcendental_operator_weight: 1,
            eml_operator_weight: 1,
        };
        let error = extract_profiled_pareto("(ln x)", &[invalid], 12).unwrap_err();
        assert!(matches!(error, EgraphSpikeError::InvalidCostProfile(_)));

        let duplicate = ParetoCostProfile::compact();
        let error =
            extract_profiled_pareto("(ln x)", &[duplicate.clone(), duplicate], 12).unwrap_err();
        assert!(matches!(error, EgraphSpikeError::InvalidCostProfile(_)));
    }

    #[test]
    fn rejects_zero_saturation_limit() {
        let error =
            extract_profiled_pareto("(ln x)", &[ParetoCostProfile::compact()], 0).unwrap_err();
        assert!(matches!(error, EgraphSpikeError::InvalidCostProfile(_)));
    }
}
