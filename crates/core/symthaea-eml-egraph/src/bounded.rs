//! Exact bounded Pareto reference over an explicitly declared expression grammar.
//!
//! This enumerates every syntax tree admitted by the supplied grammar up to the
//! declared node/depth limits, then keeps only trees present in the supplied
//! e-graph root class. The result is exact only for that finite grammar and the
//! exact e-graph snapshot supplied by the caller. It is not a global extractor.

use std::collections::BTreeSet;

use egg::{Id, Language, RecExpr, Runner};

use super::{EgraphSpikeError, SymbolLang, parse};
use crate::pareto::ExpressionCostVector;

const MAX_BOUNDED_AST_NODES: usize = 64;
const MAX_BOUNDED_AST_DEPTH: usize = 64;
const MAX_GENERATED_TERMS: usize = 1_000_000;

/// Unary operators admitted by a bounded reference grammar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum BoundedUnaryOperator {
    Exp,
    Ln,
    Sin,
    Sqrt,
}

/// Binary operators admitted by a bounded reference grammar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum BoundedBinaryOperator {
    Add,
    Div,
    Eml,
    Mul,
    Pow,
    Sub,
}

/// A finite syntax grammar. Atoms must each parse to exactly one leaf node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundedExpressionGrammar {
    pub atoms: Vec<String>,
    pub unary_operators: Vec<BoundedUnaryOperator>,
    pub binary_operators: Vec<BoundedBinaryOperator>,
}

impl BoundedExpressionGrammar {
    pub fn validate(&self) -> Result<(), EgraphSpikeError> {
        if self.atoms.is_empty() {
            return Err(invalid("bounded grammar requires at least one atom"));
        }

        let mut seen_atoms = BTreeSet::new();
        for atom in &self.atoms {
            let parsed = parse(atom)?;
            let nodes = parsed.as_ref();
            if nodes.len() != 1 || !nodes[0].is_leaf() {
                return Err(invalid(format!(
                    "grammar atom must be a single leaf expression: {atom}"
                )));
            }
            if !seen_atoms.insert(parsed.to_string()) {
                return Err(invalid(format!("duplicate grammar atom: {atom}")));
            }
        }

        let mut seen_unary = BTreeSet::new();
        for operator in &self.unary_operators {
            if !seen_unary.insert(*operator) {
                return Err(invalid(format!("duplicate unary operator: {operator:?}")));
            }
        }

        let mut seen_binary = BTreeSet::new();
        for operator in &self.binary_operators {
            if !seen_binary.insert(*operator) {
                return Err(invalid(format!("duplicate binary operator: {operator:?}")));
            }
        }

        Ok(())
    }
}

/// Hard limits for exhaustive syntax-tree generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoundedEnumerationLimits {
    pub max_ast_nodes: usize,
    pub max_ast_depth: usize,
    /// Maximum number of unique syntax trees generated, including non-matches.
    pub max_generated_terms: usize,
}

/// Exact operator inventory retained separately from the current four-dimensional objective.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BoundedOperatorHistogram {
    pub add: u64,
    pub div: u64,
    pub eml: u64,
    pub mul: u64,
    pub pow: u64,
    pub sub: u64,
    pub exp: u64,
    pub ln: u64,
    pub sin: u64,
    pub sqrt: u64,
}

/// One expression found in the requested e-graph root class.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundedParetoCandidate {
    pub expression: String,
    pub costs: ExpressionCostVector,
    /// Operator identity is retained even when the current objective does not score it.
    pub operator_histogram: BoundedOperatorHistogram,
}

/// Exactness is deliberately split into two independent statements:
/// - enumeration_complete concerns the finite syntax grammar and stated bounds;
/// - egraph_saturation_complete is derived from the actual Runner stop reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundedParetoReport {
    pub frontier: Vec<BoundedParetoCandidate>,
    /// Every grammar term found in the requested root class, before dominance filtering.
    pub equivalent_candidates: Vec<BoundedParetoCandidate>,
    pub enumerated_expression_count: usize,
    pub matching_root_class_count: usize,
    /// Exact finite grammar used to generate the candidate universe.
    pub grammar: BoundedExpressionGrammar,
    /// Canonical root-class ID within this specific Runner snapshot.
    pub root_eclass_id: usize,
    pub egraph_enode_count: usize,
    pub egraph_class_count: usize,
    pub runner_iterations_completed: usize,
    pub max_ast_nodes: usize,
    pub max_ast_depth: usize,
    pub max_generated_terms: usize,
    pub enumeration_complete: bool,
    pub exact_within_bounded_grammar: bool,
    pub egraph_saturation_complete: bool,
    pub saturation_stop_reason: String,
    pub truncation_reason: Option<String>,
    pub exactness_scope: &'static str,
}

const MAX_OPERATOR_AWARE_CANDIDATES: usize = 5_000;

/// Versioned 12-dimensional objective: AST size/depth plus exact per-operator counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OperatorAwareCostVector {
    pub ast_nodes: u64,
    pub ast_depth: u64,
    pub operators: BoundedOperatorHistogram,
}

impl OperatorAwareCostVector {
    fn dominates(&self, other: &Self) -> bool {
        let left = [
            self.ast_nodes,
            self.ast_depth,
            self.operators.add,
            self.operators.div,
            self.operators.eml,
            self.operators.mul,
            self.operators.pow,
            self.operators.sub,
            self.operators.exp,
            self.operators.ln,
            self.operators.sin,
            self.operators.sqrt,
        ];
        let right = [
            other.ast_nodes,
            other.ast_depth,
            other.operators.add,
            other.operators.div,
            other.operators.eml,
            other.operators.mul,
            other.operators.pow,
            other.operators.sub,
            other.operators.exp,
            other.operators.ln,
            other.operators.sin,
            other.operators.sqrt,
        ];
        left.iter().zip(right.iter()).all(|(a, b)| a <= b)
            && left.iter().zip(right.iter()).any(|(a, b)| a < b)
    }
}

/// One candidate under the explicitly versioned operator-aware objective.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OperatorAwareParetoCandidate {
    pub candidate: BoundedParetoCandidate,
    pub costs: OperatorAwareCostVector,
}

/// A Pareto frontier under `operator-aware-v1`; exactness flags are inherited.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OperatorAwareParetoReport {
    pub objective_version: &'static str,
    pub frontier: Vec<OperatorAwareParetoCandidate>,
    pub input_candidate_count: usize,
    pub enumeration_complete: bool,
    pub exact_within_bounded_grammar: bool,
    pub egraph_saturation_complete: bool,
    pub exactness_scope: &'static str,
}

/// Compute a separate frontier over an already-enumerated bounded candidate set.
///
/// This replaces the aggregate transcendental/EML dimensions with exact counts
/// for each operator. It does not change the legacy four-dimensional frontier,
/// enumerate additional terms, or upgrade an incomplete bounded report.
pub fn extract_operator_aware_frontier(
    report: &BoundedParetoReport,
) -> Result<OperatorAwareParetoReport, EgraphSpikeError> {
    let candidates = &report.equivalent_candidates;
    if candidates.len() > MAX_OPERATOR_AWARE_CANDIDATES {
        return Err(invalid(format!(
            "operator-aware frontier candidate count {} exceeds hard cap {}",
            candidates.len(),
            MAX_OPERATOR_AWARE_CANDIDATES
        )));
    }

    let mut measured = Vec::with_capacity(candidates.len());
    for candidate in candidates {
        measured.push(OperatorAwareParetoCandidate {
            candidate: candidate.clone(),
            costs: OperatorAwareCostVector {
                ast_nodes: candidate.costs.ast_nodes,
                ast_depth: candidate.costs.ast_depth,
                operators: candidate.operator_histogram,
            },
        });
    }

    let mut frontier = Vec::new();
    for candidate in &measured {
        let dominated = measured.iter().any(|other| {
            other.candidate.expression != candidate.candidate.expression
                && other.costs.dominates(&candidate.costs)
        });
        if !dominated {
            frontier.push(candidate.clone());
        }
    }

    frontier.sort_by(|left, right| {
        left.costs
            .ast_nodes
            .cmp(&right.costs.ast_nodes)
            .then(left.costs.ast_depth.cmp(&right.costs.ast_depth))
            .then(left.costs.operators.add.cmp(&right.costs.operators.add))
            .then(left.costs.operators.div.cmp(&right.costs.operators.div))
            .then(left.costs.operators.eml.cmp(&right.costs.operators.eml))
            .then(left.costs.operators.mul.cmp(&right.costs.operators.mul))
            .then(left.costs.operators.pow.cmp(&right.costs.operators.pow))
            .then(left.costs.operators.sub.cmp(&right.costs.operators.sub))
            .then(left.costs.operators.exp.cmp(&right.costs.operators.exp))
            .then(left.costs.operators.ln.cmp(&right.costs.operators.ln))
            .then(left.costs.operators.sin.cmp(&right.costs.operators.sin))
            .then(left.costs.operators.sqrt.cmp(&right.costs.operators.sqrt))
            .then(left.candidate.expression.cmp(&right.candidate.expression))
    });

    Ok(OperatorAwareParetoReport {
        objective_version: "operator-aware-v1",
        frontier,
        input_candidate_count: candidates.len(),
        enumeration_complete: report.enumeration_complete,
        exact_within_bounded_grammar: report.exact_within_bounded_grammar,
        egraph_saturation_complete: report.egraph_saturation_complete,
        exactness_scope: report.exactness_scope,
    })
}

/// Objective dimension minimized by an epsilon-constraint selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundedObjectiveDimension {
    AstNodes,
    TranscendentalOperators,
    EmlOperators,
    AstDepth,
}

/// Inclusive upper bounds for all four structural objective dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoundedEpsilonBounds {
    pub max_ast_nodes: u64,
    pub max_transcendental_operators: u64,
    pub max_eml_operators: u64,
    pub max_ast_depth: u64,
}

/// Selection produced by minimizing one objective under explicit epsilon bounds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundedEpsilonSelection {
    pub candidate: BoundedParetoCandidate,
    pub objective: BoundedObjectiveDimension,
    pub objective_value: u64,
    pub exact_within_bounded_grammar: bool,
    pub egraph_saturation_complete: bool,
    pub exactness_scope: &'static str,
}

/// Minimize one objective among frontier candidates satisfying all inclusive epsilon bounds.
///
/// A missing feasible candidate returns `Ok(None)`. The selection inherits the
/// source report's bounded-enumeration and Runner-saturation claims unchanged.
pub fn select_epsilon_constrained(
    report: &BoundedParetoReport,
    objective: BoundedObjectiveDimension,
    bounds: BoundedEpsilonBounds,
) -> Option<BoundedEpsilonSelection> {
    report
        .frontier
        .iter()
        .filter(|candidate| {
            candidate.costs.ast_nodes <= bounds.max_ast_nodes
                && candidate.costs.transcendental_operators <= bounds.max_transcendental_operators
                && candidate.costs.eml_operators <= bounds.max_eml_operators
                && candidate.costs.ast_depth <= bounds.max_ast_depth
        })
        .min_by(|left, right| {
            let left_objective = objective_value(&left.costs, objective);
            let right_objective = objective_value(&right.costs, objective);
            left_objective
                .cmp(&right_objective)
                .then(left.costs.ast_nodes.cmp(&right.costs.ast_nodes))
                .then(
                    left.costs
                        .transcendental_operators
                        .cmp(&right.costs.transcendental_operators),
                )
                .then(left.costs.eml_operators.cmp(&right.costs.eml_operators))
                .then(left.costs.ast_depth.cmp(&right.costs.ast_depth))
                .then(left.expression.cmp(&right.expression))
        })
        .map(|candidate| BoundedEpsilonSelection {
            candidate: candidate.clone(),
            objective,
            objective_value: objective_value(&candidate.costs, objective),
            exact_within_bounded_grammar: report.exact_within_bounded_grammar,
            egraph_saturation_complete: report.egraph_saturation_complete,
            exactness_scope: report.exactness_scope,
        })
}

fn objective_value(costs: &ExpressionCostVector, objective: BoundedObjectiveDimension) -> u64 {
    match objective {
        BoundedObjectiveDimension::AstNodes => costs.ast_nodes,
        BoundedObjectiveDimension::TranscendentalOperators => costs.transcendental_operators,
        BoundedObjectiveDimension::EmlOperators => costs.eml_operators,
        BoundedObjectiveDimension::AstDepth => costs.ast_depth,
    }
}

/// Positive weights for a weighted Chebyshev scalarization of the bounded frontier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoundedChebyshevWeights {
    pub ast_nodes: u64,
    pub transcendental_operators: u64,
    pub eml_operators: u64,
    pub ast_depth: u64,
}

/// A selected candidate and the bounded-reference completeness claims it inherits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundedScalarizedSelection {
    pub candidate: BoundedParetoCandidate,
    pub chebyshev_score: u128,
    pub exact_within_bounded_grammar: bool,
    pub egraph_saturation_complete: bool,
    pub exactness_scope: &'static str,
}

/// Select one candidate from an enumerated frontier using weighted Chebyshev distance.
///
/// The supplied reference point must be component-wise no worse than every
/// frontier member, and every objective weight must be positive. A selection
/// from a truncated report remains explicitly incomplete; this function never
/// upgrades the report's exactness or saturation claims.
pub fn select_weighted_chebyshev(
    report: &BoundedParetoReport,
    reference: &ExpressionCostVector,
    weights: BoundedChebyshevWeights,
) -> Result<Option<BoundedScalarizedSelection>, EgraphSpikeError> {
    if weights.ast_nodes == 0
        || weights.transcendental_operators == 0
        || weights.eml_operators == 0
        || weights.ast_depth == 0
    {
        return Err(invalid(
            "all weighted Chebyshev objective weights must be positive",
        ));
    }

    let mut selected: Option<(BoundedParetoCandidate, u128)> = None;
    for candidate in &report.frontier {
        if reference.ast_nodes > candidate.costs.ast_nodes
            || reference.transcendental_operators > candidate.costs.transcendental_operators
            || reference.eml_operators > candidate.costs.eml_operators
            || reference.ast_depth > candidate.costs.ast_depth
        {
            return Err(invalid(
                "Chebyshev reference point must be component-wise <= every frontier candidate",
            ));
        }

        let score = (u128::from(candidate.costs.ast_nodes - reference.ast_nodes)
            * u128::from(weights.ast_nodes))
        .max(
            u128::from(
                candidate.costs.transcendental_operators - reference.transcendental_operators,
            ) * u128::from(weights.transcendental_operators),
        )
        .max(
            u128::from(candidate.costs.eml_operators - reference.eml_operators)
                * u128::from(weights.eml_operators),
        )
        .max(
            u128::from(candidate.costs.ast_depth - reference.ast_depth)
                * u128::from(weights.ast_depth),
        );

        let replace = selected.as_ref().is_none_or(|(best, best_score)| {
            score < *best_score || (score == *best_score && candidate.expression < best.expression)
        });
        if replace {
            selected = Some((candidate.clone(), score));
        }
    }

    Ok(
        selected.map(|(candidate, chebyshev_score)| BoundedScalarizedSelection {
            candidate,
            chebyshev_score,
            exact_within_bounded_grammar: report.exact_within_bounded_grammar,
            egraph_saturation_complete: report.egraph_saturation_complete,
            exactness_scope: report.exactness_scope,
        }),
    )
}

fn invalid(message: impl Into<String>) -> EgraphSpikeError {
    EgraphSpikeError::InvalidBoundedReference(message.into())
}

fn unary_node(operator: BoundedUnaryOperator) -> SymbolLang {
    match operator {
        BoundedUnaryOperator::Exp => SymbolLang::Exp(Id::from(0)),
        BoundedUnaryOperator::Ln => SymbolLang::Ln(Id::from(0)),
        BoundedUnaryOperator::Sin => SymbolLang::Sin(Id::from(0)),
        BoundedUnaryOperator::Sqrt => SymbolLang::Sqrt(Id::from(0)),
    }
}

fn binary_node(operator: BoundedBinaryOperator) -> SymbolLang {
    match operator {
        BoundedBinaryOperator::Add => SymbolLang::Add([Id::from(0), Id::from(1)]),
        BoundedBinaryOperator::Div => SymbolLang::Div([Id::from(0), Id::from(1)]),
        BoundedBinaryOperator::Eml => SymbolLang::Eml([Id::from(0), Id::from(1)]),
        BoundedBinaryOperator::Mul => SymbolLang::Mul([Id::from(0), Id::from(1)]),
        BoundedBinaryOperator::Pow => SymbolLang::Pow([Id::from(0), Id::from(1)]),
        BoundedBinaryOperator::Sub => SymbolLang::Sub([Id::from(0), Id::from(1)]),
    }
}

fn join_unary(operator: BoundedUnaryOperator, child: &RecExpr<SymbolLang>) -> RecExpr<SymbolLang> {
    unary_node(operator).join_recexprs(|_| child)
}

fn join_binary(
    operator: BoundedBinaryOperator,
    left: &RecExpr<SymbolLang>,
    right: &RecExpr<SymbolLang>,
) -> RecExpr<SymbolLang> {
    binary_node(operator).join_recexprs(|child| if usize::from(child) == 0 { left } else { right })
}

fn expression_depth(expression: &RecExpr<SymbolLang>) -> usize {
    let mut depths = Vec::with_capacity(expression.as_ref().len());
    for node in expression.as_ref() {
        let child_depth = node
            .children()
            .iter()
            .map(|child| depths[usize::from(*child)])
            .max()
            .unwrap_or(0);
        depths.push(child_depth + 1);
    }
    *depths.last().unwrap_or(&0)
}

fn measure_operator_histogram(expression: &RecExpr<SymbolLang>) -> BoundedOperatorHistogram {
    let mut histogram = BoundedOperatorHistogram::default();
    for node in expression.as_ref() {
        match node {
            SymbolLang::Add(_) => histogram.add += 1,
            SymbolLang::Div(_) => histogram.div += 1,
            SymbolLang::Eml(_) => histogram.eml += 1,
            SymbolLang::Mul(_) => histogram.mul += 1,
            SymbolLang::Pow(_) => histogram.pow += 1,
            SymbolLang::Sub(_) => histogram.sub += 1,
            SymbolLang::Exp(_) => histogram.exp += 1,
            SymbolLang::Ln(_) => histogram.ln += 1,
            SymbolLang::Sin(_) => histogram.sin += 1,
            SymbolLang::Sqrt(_) => histogram.sqrt += 1,
            _ => {}
        }
    }
    histogram
}

fn measure_bounded(expression: &RecExpr<SymbolLang>) -> ExpressionCostVector {
    let nodes = expression.as_ref();
    let transcendental_operators = nodes
        .iter()
        .filter(|node| {
            matches!(
                node,
                SymbolLang::Exp(_) | SymbolLang::Ln(_) | SymbolLang::Sin(_) | SymbolLang::Sqrt(_)
            )
        })
        .count() as u64;
    let eml_operators = nodes
        .iter()
        .filter(|node| matches!(node, SymbolLang::Eml(_)))
        .count() as u64;

    ExpressionCostVector {
        ast_nodes: nodes.len() as u64,
        transcendental_operators,
        eml_operators,
        ast_depth: expression_depth(expression) as u64,
    }
}

fn insert_term(
    expression: RecExpr<SymbolLang>,
    node_count: usize,
    levels: &mut [Vec<RecExpr<SymbolLang>>],
    seen: &mut [BTreeSet<String>],
    generated_count: &mut usize,
    cap: usize,
) -> bool {
    let key = expression.to_string();
    if seen[node_count].contains(&key) {
        return true;
    }
    if *generated_count >= cap {
        return false;
    }

    seen[node_count].insert(key);
    levels[node_count].push(expression);
    *generated_count += 1;
    true
}

fn dominates(left: &ExpressionCostVector, right: &ExpressionCostVector) -> bool {
    let le_all = left.ast_nodes <= right.ast_nodes
        && left.transcendental_operators <= right.transcendental_operators
        && left.eml_operators <= right.eml_operators
        && left.ast_depth <= right.ast_depth;
    let lt_any = left.ast_nodes < right.ast_nodes
        || left.transcendental_operators < right.transcendental_operators
        || left.eml_operators < right.eml_operators
        || left.ast_depth < right.ast_depth;
    le_all && lt_any
}

/// Enumerate the exact nondominated frontier within a finite grammar and e-graph snapshot.
///
/// This performs exhaustive syntax-tree generation, not e-graph node traversal:
/// each generated term is checked with `Runner.egraph.lookup_expr` and retained
/// only if it belongs to `root`. The actual Runner supplies the e-graph and
/// stop reason, so callers cannot separately assert saturation completeness.
///
/// Reaching `max_generated_terms` before the grammar is exhausted yields a
/// truncated report and never sets `exact_within_bounded_grammar`.
pub fn extract_exact_bounded_pareto(
    runner: &Runner<SymbolLang, ()>,
    root: Id,
    grammar: &BoundedExpressionGrammar,
    limits: BoundedEnumerationLimits,
) -> Result<BoundedParetoReport, EgraphSpikeError> {
    grammar.validate()?;
    if limits.max_ast_nodes == 0 || limits.max_ast_depth == 0 || limits.max_generated_terms == 0 {
        return Err(invalid(
            "node, depth, and generated-term limits must all be positive",
        ));
    }
    if limits.max_ast_nodes > MAX_BOUNDED_AST_NODES
        || limits.max_ast_depth > MAX_BOUNDED_AST_DEPTH
        || limits.max_generated_terms > MAX_GENERATED_TERMS
    {
        return Err(invalid(format!(
            "bounded reference hard limits are nodes/depth <= {MAX_BOUNDED_AST_NODES} and generated terms <= {MAX_GENERATED_TERMS}"
        )));
    }

    let canonical_root = runner.egraph.find(root);
    let mut levels: Vec<Vec<RecExpr<SymbolLang>>> =
        (0..=limits.max_ast_nodes).map(|_| Vec::new()).collect();
    let mut seen: Vec<BTreeSet<String>> = (0..=limits.max_ast_nodes)
        .map(|_| BTreeSet::new())
        .collect();
    let mut generated_count = 0usize;
    let mut truncation_reason = None;

    for atom in &grammar.atoms {
        let expression = parse(atom)?;
        if !insert_term(
            expression,
            1,
            &mut levels,
            &mut seen,
            &mut generated_count,
            limits.max_generated_terms,
        ) {
            truncation_reason = Some(format!(
                "max_generated_terms={} reached while inserting grammar atoms",
                limits.max_generated_terms
            ));
            break;
        }
    }

    'sizes: for size in 2..=limits.max_ast_nodes {
        if truncation_reason.is_some() {
            break 'sizes;
        }
        let child_terms = levels[size - 1].clone();
        for operator in &grammar.unary_operators {
            for child in &child_terms {
                if expression_depth(child) + 1 > limits.max_ast_depth {
                    continue;
                }
                let expression = join_unary(*operator, child);
                if !insert_term(
                    expression,
                    size,
                    &mut levels,
                    &mut seen,
                    &mut generated_count,
                    limits.max_generated_terms,
                ) {
                    truncation_reason = Some(format!(
                        "max_generated_terms={} reached at ast_nodes={size}",
                        limits.max_generated_terms
                    ));
                    break 'sizes;
                }
            }
        }

        for left_size in 1..(size - 1) {
            let right_size = size - 1 - left_size;
            let left_terms = levels[left_size].clone();
            let right_terms = levels[right_size].clone();

            for operator in &grammar.binary_operators {
                for left in &left_terms {
                    for right in &right_terms {
                        if 1 + expression_depth(left).max(expression_depth(right))
                            > limits.max_ast_depth
                        {
                            continue;
                        }
                        let expression = join_binary(*operator, left, right);
                        if !insert_term(
                            expression,
                            size,
                            &mut levels,
                            &mut seen,
                            &mut generated_count,
                            limits.max_generated_terms,
                        ) {
                            truncation_reason = Some(format!(
                                "max_generated_terms={} reached at ast_nodes={size}",
                                limits.max_generated_terms
                            ));
                            break 'sizes;
                        }
                    }
                }
            }
        }
    }

    let enumeration_complete = truncation_reason.is_none();
    let saturation_stop_reason = format!("{:?}", runner.stop_reason);
    let egraph_saturation_complete = matches!(
        runner.stop_reason.as_ref(),
        Some(egg::StopReason::Saturated)
    );
    let mut equivalent_candidates = Vec::new();
    for terms in levels.iter().skip(1) {
        for expression in terms {
            if runner
                .egraph
                .lookup_expr(expression)
                .is_some_and(|candidate_root| runner.egraph.find(candidate_root) == canonical_root)
            {
                equivalent_candidates.push(BoundedParetoCandidate {
                    expression: expression.to_string(),
                    costs: measure_bounded(expression),
                    operator_histogram: measure_operator_histogram(expression),
                });
            }
        }
    }

    equivalent_candidates.sort_by(|left, right| {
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

    let frontier: Vec<_> = equivalent_candidates
        .iter()
        .filter(|candidate| {
            !equivalent_candidates.iter().any(|other| {
                other.expression != candidate.expression
                    && dominates(&other.costs, &candidate.costs)
            })
        })
        .cloned()
        .collect();

    Ok(BoundedParetoReport {
        frontier,
        matching_root_class_count: equivalent_candidates.len(),
        equivalent_candidates,
        enumerated_expression_count: generated_count,
        grammar: grammar.clone(),
        root_eclass_id: usize::from(canonical_root),
        egraph_enode_count: runner.egraph.total_size(),
        egraph_class_count: runner.egraph.number_of_classes(),
        runner_iterations_completed: runner.iterations.len(),
        max_ast_nodes: limits.max_ast_nodes,
        max_ast_depth: limits.max_ast_depth,
        max_generated_terms: limits.max_generated_terms,
        enumeration_complete,
        exact_within_bounded_grammar: enumeration_complete,
        egraph_saturation_complete,
        saturation_stop_reason,
        truncation_reason,
        exactness_scope: "all grammar-generated trees within the declared node/depth bounds and the supplied e-graph snapshot",
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use egg::{EGraph, Runner};

    fn small_graph() -> (Runner<SymbolLang, ()>, Id) {
        let original: RecExpr<SymbolLang> = "(exp x)".parse().unwrap();
        let runner = Runner::default()
            .with_expr(&original)
            .with_iter_limit(12)
            .run(&super::super::rewrite_rules());
        let root = runner.egraph.find(runner.roots[0]);
        (runner, root)
    }

    fn grammar() -> BoundedExpressionGrammar {
        BoundedExpressionGrammar {
            atoms: vec!["x".to_string(), "1".to_string()],
            unary_operators: vec![BoundedUnaryOperator::Exp],
            binary_operators: vec![BoundedBinaryOperator::Eml],
        }
    }

    fn limits() -> BoundedEnumerationLimits {
        BoundedEnumerationLimits {
            max_ast_nodes: 3,
            max_ast_depth: 3,
            max_generated_terms: 1_000,
        }
    }

    #[test]
    fn exhaustive_small_reference_finds_both_equivalent_tradeoffs() {
        let (runner, root) = small_graph();
        let report = extract_exact_bounded_pareto(&runner, root, &grammar(), limits()).unwrap();

        assert!(report.enumeration_complete);
        assert!(report.exact_within_bounded_grammar);
        assert_eq!(report.matching_root_class_count, 2);
        assert_eq!(report.frontier.len(), 2);
        assert_eq!(report.grammar, grammar());
        assert_eq!(report.egraph_enode_count, runner.egraph.total_size());
        assert_eq!(report.egraph_class_count, runner.egraph.number_of_classes());
        assert_eq!(report.runner_iterations_completed, runner.iterations.len());
        assert!(
            report
                .frontier
                .iter()
                .any(|candidate| candidate.expression == "(exp x)")
        );

        // Compare the profile-sampled result to the exact bounded reference.
        let sampled = super::super::pareto::extract_profiled_pareto(
            "(exp x)",
            &[
                super::super::pareto::ParetoCostProfile::compact(),
                super::super::pareto::ParetoCostProfile::eml_native(),
            ],
            12,
        )
        .unwrap();
        let exact_ids: BTreeSet<_> = report
            .frontier
            .iter()
            .map(|c| c.expression.as_str())
            .collect();
        let sampled_ids: BTreeSet<_> = sampled
            .frontier
            .iter()
            .map(|c| c.expression.as_str())
            .collect();
        let true_positives = exact_ids.intersection(&sampled_ids).count();
        let precision = true_positives as f64 / sampled_ids.len() as f64;
        let recall = true_positives as f64 / exact_ids.len() as f64;
        assert_eq!(precision, 1.0);
        assert_eq!(recall, 1.0);
        assert!(
            report
                .frontier
                .iter()
                .any(|candidate| candidate.expression == "(eml x 1)")
        );
    }

    #[test]
    fn exhaustive_log_to_eml_reference_finds_rewrite_derived_tradeoff() {
        let original: RecExpr<SymbolLang> = "(ln x)".parse().unwrap();
        let runner = Runner::default()
            .with_expr(&original)
            .with_iter_limit(12)
            .run(&super::super::rewrite_rules());
        let root = runner.egraph.find(runner.roots[0]);
        let grammar = BoundedExpressionGrammar {
            atoms: vec!["x".to_string(), "1".to_string()],
            unary_operators: vec![BoundedUnaryOperator::Ln],
            binary_operators: vec![BoundedBinaryOperator::Eml],
        };
        let limits = BoundedEnumerationLimits {
            max_ast_nodes: 7,
            max_ast_depth: 4,
            max_generated_terms: 10_000,
        };
        let report = extract_exact_bounded_pareto(&runner, root, &grammar, limits).unwrap();

        assert!(report.enumeration_complete);
        assert_eq!(report.matching_root_class_count, 2);
        assert_eq!(report.frontier.len(), 2);
        assert!(
            report
                .frontier
                .iter()
                .any(|item| item.expression == "(ln x)")
        );
        let eml_form = report
            .frontier
            .iter()
            .find(|item| item.expression == "(eml 1 (eml (eml 1 x) 1))")
            .unwrap();
        assert_eq!(eml_form.operator_histogram.eml, 3);
    }

    #[test]
    fn exhaustive_pow2_to_mul_reference_checks_second_production_rewrite() {
        let original: RecExpr<SymbolLang> = "(pow x 2)".parse().unwrap();
        let runner = Runner::default()
            .with_expr(&original)
            .with_iter_limit(12)
            .run(&super::super::rewrite_rules());
        let root = runner.egraph.find(runner.roots[0]);
        let grammar = BoundedExpressionGrammar {
            atoms: vec!["x".to_string(), "2".to_string()],
            unary_operators: vec![],
            binary_operators: vec![BoundedBinaryOperator::Mul, BoundedBinaryOperator::Pow],
        };
        let limits = BoundedEnumerationLimits {
            max_ast_nodes: 3,
            max_ast_depth: 2,
            max_generated_terms: 100,
        };
        let report = extract_exact_bounded_pareto(&runner, root, &grammar, limits).unwrap();

        assert!(report.enumeration_complete);
        assert_eq!(report.matching_root_class_count, 2);
        let power = report
            .equivalent_candidates
            .iter()
            .find(|item| item.expression == "(pow x 2)")
            .unwrap();
        let multiplication = report
            .equivalent_candidates
            .iter()
            .find(|item| item.expression == "(mul x x)")
            .unwrap();
        assert_eq!(power.operator_histogram.pow, 1);
        assert_eq!(power.operator_histogram.mul, 0);
        assert_eq!(multiplication.operator_histogram.pow, 0);
        assert_eq!(multiplication.operator_histogram.mul, 1);
        assert_eq!(power.costs, multiplication.costs);
    }

    #[test]
    fn bounded_reference_records_truncation_instead_of_claiming_exactness() {
        let (runner, root) = small_graph();
        let capped = BoundedEnumerationLimits {
            max_generated_terms: 1,
            ..limits()
        };
        let report = extract_exact_bounded_pareto(&runner, root, &grammar(), capped).unwrap();

        assert!(!report.enumeration_complete);
        assert!(!report.exact_within_bounded_grammar);
        assert!(report.truncation_reason.is_some());
    }

    #[test]
    fn rewrite_saturation_and_bounded_enumeration_are_separate_claims() {
        let (mut runner, root) = small_graph();
        runner.stop_reason = Some(egg::StopReason::IterationLimit(12));
        let report = extract_exact_bounded_pareto(&runner, root, &grammar(), limits()).unwrap();

        assert!(report.enumeration_complete);
        assert!(!report.egraph_saturation_complete);
        assert!(report.saturation_stop_reason.contains("IterationLimit(12)"));
    }

    #[test]
    fn depth_bound_excludes_deeper_equivalent_terms_without_claiming_truncation() {
        let (runner, root) = small_graph();
        let bounded = BoundedEnumerationLimits {
            max_ast_depth: 1,
            ..limits()
        };
        let report = extract_exact_bounded_pareto(&runner, root, &grammar(), bounded).unwrap();

        assert!(report.enumeration_complete);
        assert!(report.exact_within_bounded_grammar);
        assert_eq!(report.matching_root_class_count, 0);
    }

    #[test]
    fn exact_reference_finds_nonsupported_point_missed_by_positive_scalar_profiles() {
        // This is a manually merged synthetic e-class. It tests extraction
        // geometry only; it does not claim that these three expressions are
        // equivalent under the production EML rewrite theory.
        let expressions = [
            "(eml (eml (eml x x) x) x)",         // (7 nodes, 0 trans, 3 EML, depth 4)
            "(eml (mul (eml (exp x) x) x) x)",   // (8 nodes, 1 trans, 2 EML, depth 5)
            "(mul (mul x x) (mul (mul x x) x))", // (9 nodes, 0 trans, 0 EML, depth 4)
        ];
        let mut egraph = EGraph::<SymbolLang, ()>::default();
        let first = parse(expressions[0]).unwrap();
        let root = egraph.add_expr(&first);
        for expression in &expressions[1..] {
            let parsed = parse(expression).unwrap();
            let equivalent = egraph.add_expr(&parsed);
            egraph.union(root, equivalent);
        }
        egraph.rebuild();
        let no_rules: Vec<egg::Rewrite<SymbolLang, ()>> = Vec::new();
        let runner = Runner::default().with_egraph(egraph).run(&no_rules);
        let root = runner.egraph.find(root);
        let grammar = BoundedExpressionGrammar {
            atoms: vec!["x".to_string()],
            unary_operators: vec![BoundedUnaryOperator::Exp],
            binary_operators: vec![BoundedBinaryOperator::Eml, BoundedBinaryOperator::Mul],
        };
        let bounded = BoundedEnumerationLimits {
            max_ast_nodes: 9,
            max_ast_depth: 5,
            max_generated_terms: 100_000,
        };
        let report = extract_exact_bounded_pareto(&runner, root, &grammar, bounded).unwrap();

        assert!(report.enumeration_complete);
        assert_eq!(report.matching_root_class_count, 3);
        assert_eq!(report.frontier.len(), 3);
        let candidate = |expression: &str| {
            report
                .frontier
                .iter()
                .find(|item| item.expression == expression)
                .unwrap()
        };
        let a = candidate(expressions[0]);
        let b = candidate(expressions[1]);
        let c = candidate(expressions[2]);
        assert_eq!(
            (
                a.costs.ast_nodes,
                a.costs.transcendental_operators,
                a.costs.eml_operators,
                a.costs.ast_depth
            ),
            (7, 0, 3, 4)
        );
        assert_eq!(
            (
                b.costs.ast_nodes,
                b.costs.transcendental_operators,
                b.costs.eml_operators,
                b.costs.ast_depth
            ),
            (8, 1, 2, 5)
        );
        assert_eq!(
            (
                c.costs.ast_nodes,
                c.costs.transcendental_operators,
                c.costs.eml_operators,
                c.costs.ast_depth
            ),
            (9, 0, 0, 4)
        );

        // No positive AST weight and non-negative operator weights can make
        // B a weighted-sum minimizer: B <= A implies eml_weight >=
        // ast_weight + trans_weight, while B <= C implies
        // trans_weight + 2*eml_weight <= ast_weight. These are incompatible.
        let scalar_score =
            |costs: &ExpressionCostVector, profile: &super::super::pareto::ParetoCostProfile| {
                u128::from(costs.ast_nodes) * u128::from(profile.ast_node_weight)
                    + u128::from(costs.transcendental_operators)
                        * u128::from(profile.transcendental_operator_weight)
                    + u128::from(costs.eml_operators) * u128::from(profile.eml_operator_weight)
            };
        let profiles = [
            super::super::pareto::ParetoCostProfile::compact(),
            super::super::pareto::ParetoCostProfile::eml_native(),
        ];
        for profile in profiles {
            let best = [a, b, c]
                .into_iter()
                .min_by_key(|item| scalar_score(&item.costs, &profile))
                .unwrap();
            assert_ne!(best.expression, expressions[1]);
        }
        for ast_weight in 1..=8 {
            for trans_weight in 0..=8 {
                for eml_weight in 0..=8 {
                    let profile = super::super::pareto::ParetoCostProfile::new(
                        "bounded-weight-grid",
                        ast_weight,
                        trans_weight,
                        eml_weight,
                    )
                    .unwrap();
                    let score_a = scalar_score(&a.costs, &profile);
                    let score_b = scalar_score(&b.costs, &profile);
                    let score_c = scalar_score(&c.costs, &profile);
                    assert!(score_b > score_a || score_b > score_c);
                }
            }
        }

        // A weighted Chebyshev selector around the component-wise ideal
        // point (7, 0, 0, 4) recovers the unsupported point B.
        let selection = select_weighted_chebyshev(
            &report,
            &ExpressionCostVector {
                ast_nodes: 7,
                transcendental_operators: 0,
                eml_operators: 0,
                ast_depth: 4,
            },
            BoundedChebyshevWeights {
                ast_nodes: 2,
                transcendental_operators: 1,
                eml_operators: 1,
                ast_depth: 1,
            },
        )
        .unwrap()
        .unwrap();
        assert_eq!(selection.candidate.expression, expressions[1]);
        assert_eq!(selection.chebyshev_score, 2);
        assert!(selection.exact_within_bounded_grammar);
        assert!(selection.egraph_saturation_complete);
        assert_eq!(selection.exactness_scope, report.exactness_scope);

        // Epsilon constraints recover the same unsupported point: A violates
        // the EML bound, C violates the AST-node bound, leaving B feasible.
        let epsilon = select_epsilon_constrained(
            &report,
            BoundedObjectiveDimension::AstNodes,
            BoundedEpsilonBounds {
                max_ast_nodes: 8,
                max_transcendental_operators: 1,
                max_eml_operators: 2,
                max_ast_depth: 5,
            },
        )
        .unwrap();
        assert_eq!(epsilon.candidate.expression, expressions[1]);
        assert_eq!(epsilon.objective, BoundedObjectiveDimension::AstNodes);
        assert_eq!(epsilon.objective_value, 8);
        assert!(epsilon.exact_within_bounded_grammar);
        assert!(epsilon.egraph_saturation_complete);
    }

    #[test]
    fn epsilon_selection_returns_none_and_never_upgrades_incomplete_reports() {
        let (runner, root) = small_graph();
        let mut report = extract_exact_bounded_pareto(&runner, root, &grammar(), limits()).unwrap();
        report.exact_within_bounded_grammar = false;
        report.enumeration_complete = false;
        report.egraph_saturation_complete = false;

        let no_candidate = select_epsilon_constrained(
            &report,
            BoundedObjectiveDimension::AstNodes,
            BoundedEpsilonBounds {
                max_ast_nodes: 0,
                max_transcendental_operators: 0,
                max_eml_operators: 0,
                max_ast_depth: 0,
            },
        );
        assert!(no_candidate.is_none());

        let selected = select_epsilon_constrained(
            &report,
            BoundedObjectiveDimension::AstNodes,
            BoundedEpsilonBounds {
                max_ast_nodes: 10,
                max_transcendental_operators: 10,
                max_eml_operators: 10,
                max_ast_depth: 10,
            },
        )
        .unwrap();
        assert!(!selected.exact_within_bounded_grammar);
        assert!(!selected.egraph_saturation_complete);
    }

    #[test]
    fn weighted_chebyshev_rejects_zero_weights_and_invalid_reference_points() {
        let (runner, root) = small_graph();
        let report = extract_exact_bounded_pareto(&runner, root, &grammar(), limits()).unwrap();
        let reference = ExpressionCostVector {
            ast_nodes: 1,
            transcendental_operators: 0,
            eml_operators: 0,
            ast_depth: 1,
        };
        let zero_weight = BoundedChebyshevWeights {
            ast_nodes: 0,
            transcendental_operators: 1,
            eml_operators: 1,
            ast_depth: 1,
        };
        assert!(select_weighted_chebyshev(&report, &reference, zero_weight).is_err());

        let invalid_reference = ExpressionCostVector {
            ast_nodes: 100,
            ..reference
        };
        let positive_weights = BoundedChebyshevWeights {
            ast_nodes: 1,
            transcendental_operators: 1,
            eml_operators: 1,
            ast_depth: 1,
        };
        assert!(select_weighted_chebyshev(&report, &invalid_reference, positive_weights).is_err());
    }

    #[test]
    fn operator_aware_frontier_separates_pow_and_mul_when_legacy_objective_ties() {
        let original: RecExpr<SymbolLang> = "(pow x 2)".parse().unwrap();
        let runner = Runner::default()
            .with_expr(&original)
            .with_iter_limit(12)
            .run(&super::super::rewrite_rules());
        let root = runner.egraph.find(runner.roots[0]);
        let grammar = BoundedExpressionGrammar {
            atoms: vec!["x".to_string(), "2".to_string()],
            unary_operators: vec![],
            binary_operators: vec![BoundedBinaryOperator::Mul, BoundedBinaryOperator::Pow],
        };
        let limits = BoundedEnumerationLimits {
            max_ast_nodes: 3,
            max_ast_depth: 2,
            max_generated_terms: 100,
        };
        let report = extract_exact_bounded_pareto(&runner, root, &grammar, limits).unwrap();
        let power = report
            .equivalent_candidates
            .iter()
            .find(|item| item.expression == "(pow x 2)")
            .unwrap();
        let multiplication = report
            .equivalent_candidates
            .iter()
            .find(|item| item.expression == "(mul x x)")
            .unwrap();
        assert_eq!(power.costs, multiplication.costs);
        let aware = extract_operator_aware_frontier(&report).unwrap();
        assert_eq!(aware.objective_version, "operator-aware-v1");
        assert_eq!(aware.input_candidate_count, 2);
        assert!(
            aware
                .frontier
                .iter()
                .any(|item| item.candidate.expression == "(pow x 2)")
        );
        assert!(
            aware
                .frontier
                .iter()
                .any(|item| item.candidate.expression == "(mul x x)")
        );
        let power_aware = aware
            .frontier
            .iter()
            .find(|item| item.candidate.expression == "(pow x 2)")
            .unwrap();
        let mul_aware = aware
            .frontier
            .iter()
            .find(|item| item.candidate.expression == "(mul x x)")
            .unwrap();
        assert_eq!(power_aware.costs.operators.pow, 1);
        assert_eq!(power_aware.costs.operators.mul, 0);
        assert_eq!(mul_aware.costs.operators.pow, 0);
        assert_eq!(mul_aware.costs.operators.mul, 1);
        assert!(aware.enumeration_complete);
        assert_eq!(aware.exactness_scope, report.exactness_scope);
    }

    #[test]
    fn operator_aware_frontier_preserves_incomplete_source_flags() {
        let (runner, root) = small_graph();
        let mut report = extract_exact_bounded_pareto(&runner, root, &grammar(), limits()).unwrap();
        report.enumeration_complete = false;
        report.exact_within_bounded_grammar = false;
        report.egraph_saturation_complete = false;
        let aware = extract_operator_aware_frontier(&report).unwrap();
        assert!(!aware.enumeration_complete);
        assert!(!aware.exact_within_bounded_grammar);
        assert!(!aware.egraph_saturation_complete);
    }

    #[test]
    fn operator_aware_frontier_rejects_candidate_pools_above_hard_cap() {
        let (runner, root) = small_graph();
        let mut report =
            extract_exact_bounded_pareto(&runner, root, &grammar(), limits()).unwrap();
        let candidate = report.equivalent_candidates[0].clone();
        report.equivalent_candidates = vec![candidate; MAX_OPERATOR_AWARE_CANDIDATES + 1];
        assert!(extract_operator_aware_frontier(&report).is_err());
    }

    #[test]
    fn duplicate_grammar_atoms_are_rejected() {
        let (runner, root) = small_graph();
        let duplicate = BoundedExpressionGrammar {
            atoms: vec!["x".to_string(), "x".to_string()],
            ..grammar()
        };
        assert!(extract_exact_bounded_pareto(&runner, root, &duplicate, limits()).is_err());
    }
    #[test]
    fn duplicate_grammar_operators_are_rejected() {
        let (runner, root) = small_graph();
        let duplicate = BoundedExpressionGrammar {
            unary_operators: vec![BoundedUnaryOperator::Exp, BoundedUnaryOperator::Exp],
            ..grammar()
        };
        assert!(extract_exact_bounded_pareto(&runner, root, &duplicate, limits()).is_err());
    }

    #[test]
    fn hard_resource_caps_are_enforced_before_allocation() {
        let (runner, root) = small_graph();
        let oversized = BoundedEnumerationLimits {
            max_ast_nodes: MAX_BOUNDED_AST_NODES + 1,
            ..limits()
        };
        assert!(extract_exact_bounded_pareto(&runner, root, &grammar(), oversized).is_err());
    }
}
