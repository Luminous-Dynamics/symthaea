//! Standalone compile/test harness for the exact EML e-graph Pareto module.
//!
//! SymbolLang and rewrite_rules mirror the production crate's current bridge.
//! The Pareto implementation itself is included directly from ../src/pareto.rs.

use egg::{rewrite as rw, *};
use thiserror::Error;

define_language! {
    pub enum SymbolLang {
        "1" = One,
        Symbol(Symbol),
        "add" = Add([Id; 2]),
        "div" = Div([Id; 2]),
        "eml" = Eml([Id; 2]),
        "exp" = Exp(Id),
        "ln" = Ln(Id),
        "mul" = Mul([Id; 2]),
        "pow" = Pow([Id; 2]),
        "sin" = Sin(Id),
        "sub" = Sub([Id; 2]),
        "sqrt" = Sqrt(Id),
    }
}

#[derive(Debug, Error)]
pub enum EgraphSpikeError {
    #[error("failed to parse expression `{expr}`: {detail}")]
    Parse { expr: String, detail: String },
    #[error("unsupported Symthaea expression for egg bridge: {0}")]
    UnsupportedExpr(String),
    #[error("invalid Pareto extraction profile: {0}")]
    InvalidCostProfile(String),
    #[error("invalid bounded Pareto reference: {0}")]
    InvalidBoundedReference(String),
}

fn parse(expr: &str) -> Result<RecExpr<SymbolLang>, EgraphSpikeError> {
    expr.parse::<RecExpr<SymbolLang>>()
        .map_err(
            |source: RecExprParseError<FromOpError>| EgraphSpikeError::Parse {
                expr: expr.to_string(),
                detail: source.to_string(),
            },
        )
}

fn rewrite_rules() -> Vec<Rewrite<SymbolLang, ()>> {
    vec![
        rw!("exp-to-eml"; "(exp ?x)" => "(eml ?x 1)"),
        rw!("ln-to-eml"; "(ln ?x)" => "(eml 1 (eml (eml 1 ?x) 1))"),
        rw!("pow2-to-mul"; "(pow ?x 2)" => "(mul ?x ?x)"),
        rw!("pow1"; "(pow ?x 1)" => "?x"),
        rw!("pow0"; "(pow ?x 0)" => "1"),
        rw!("mul-one-left"; "(mul 1 ?x)" => "?x"),
        rw!("mul-one-right"; "(mul ?x 1)" => "?x"),
        rw!("mul-comm"; "(mul ?x ?y)" => "(mul ?y ?x)"),
        rw!("mul-assoc-right"; "(mul ?x (mul ?y ?z))" => "(mul (mul ?x ?y) ?z)"),
        rw!("mul-assoc-left"; "(mul (mul ?x ?y) ?z)" => "(mul ?x (mul ?y ?z))"),
        rw!("add-comm"; "(add ?x ?y)" => "(add ?y ?x)"),
        rw!("add-assoc-right"; "(add ?x (add ?y ?z))" => "(add (add ?x ?y) ?z)"),
        rw!("add-assoc-left"; "(add (add ?x ?y) ?z)" => "(add ?x (add ?y ?z))"),
    ]
}

#[path = "../../src/pareto.rs"]
pub mod pareto;

#[path = "../../src/bounded.rs"]
pub mod bounded;
