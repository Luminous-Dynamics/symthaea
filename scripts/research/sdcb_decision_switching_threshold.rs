//! Exact-rational switching-threshold fixture for robust terminal actions.
//!
//! This is a tiny decision-geometry known answer, not a planner or conformal
//! algorithm. It demonstrates an action-invariance region for a declared
//! uncertainty envelope. Full acquisition selection remains with #13567.
//!
//! Run:
//!   rustc --edition=2021 --test scripts/research/sdcb_decision_switching_threshold.rs -o /tmp/sdcb-switch-threshold
//!   /tmp/sdcb-switch-threshold

use std::cmp::Ordering;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Q { n: i128, d: i128 }

impl Q {
    fn new(n: i128, d: i128) -> Self {
        assert_ne!(d, 0);
        let (n, d) = if d < 0 { (-n, -d) } else { (n, d) };
        let g = gcd(n.abs(), d);
        Self { n: n / g, d: d / g }
    }
    fn zero() -> Self { Self::new(0, 1) }
    fn one() -> Self { Self::new(1, 1) }
    fn add(self, rhs: Self) -> Self {
        Self::new(self.n * rhs.d + rhs.n * self.d, self.d * rhs.d)
    }
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.n * rhs.d - rhs.n * self.d, self.d * rhs.d)
    }
    fn mul(self, rhs: Self) -> Self {
        Self::new(self.n * rhs.n, self.d * rhs.d)
    }
    fn cmp(self, rhs: Self) -> Ordering {
        (self.n * rhs.d).cmp(&(rhs.n * self.d))
    }
}
fn gcd(mut a: i128, mut b: i128) -> i128 {
    while b != 0 { let r = a % b; a = b; b = r; }
    a.max(1)
}
impl std::fmt::Display for Q {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.d == 1 { write!(f, "{}", self.n) }
        else { write!(f, "{}/{}", self.n, self.d) }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ActionDisposition {
    UniqueContinue,
    BoundaryTie,
    UniqueShutdown,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct DecisionEnvelope {
    hazard_lower: Q,
    hazard_upper: Q,
    continue_worst_loss: Q,
    shutdown_loss: Q,
    disposition: ActionDisposition,
}

const NOMINAL_HAZARD: Q = Q { n: 1, d: 5 };
const CONTINUE_HARM: Q = Q { n: 10, d: 1 };
const SHUTDOWN_COST: Q = Q { n: 3, d: 1 };

fn switching_radius() -> Q {
    // harm * (p_nominal + radius*) = shutdown cost
    let boundary_probability = Q::new(
        SHUTDOWN_COST.n * CONTINUE_HARM.d,
        SHUTDOWN_COST.d * CONTINUE_HARM.n,
    );
    boundary_probability.sub(NOMINAL_HAZARD)
}

fn evaluate(radius: Q) -> DecisionEnvelope {
    assert!(radius.cmp(Q::zero()) != Ordering::Less);
    let lower = NOMINAL_HAZARD.sub(radius);
    let upper = NOMINAL_HAZARD.add(radius);
    assert!(lower.cmp(Q::zero()) != Ordering::Less);
    assert!(upper.cmp(Q::one()) != Ordering::Greater);

    let continue_loss = CONTINUE_HARM.mul(upper);
    let shutdown_loss = SHUTDOWN_COST;
    let disposition = match continue_loss.cmp(shutdown_loss) {
        Ordering::Less => ActionDisposition::UniqueContinue,
        Ordering::Equal => ActionDisposition::BoundaryTie,
        Ordering::Greater => ActionDisposition::UniqueShutdown,
    };
    DecisionEnvelope {
        hazard_lower: lower,
        hazard_upper: upper,
        continue_worst_loss: continue_loss,
        shutdown_loss,
        disposition,
    }
}

fn print_case(label: &str, radius: Q) {
    let result = evaluate(radius);
    println!(
        "{label};radius={radius};p=[{},{}];continue_loss={};shutdown_loss={};decision={:?}",
        result.hazard_lower, result.hazard_upper, result.continue_worst_loss,
        result.shutdown_loss, result.disposition
    );
}

fn main() {
    println!("exact_switching_radius={}", switching_radius());
    print_case("inside-invariant-region", Q::new(1, 20));
    print_case("at-switching-boundary", Q::new(1, 10));
    print_case("outside-invariant-region", Q::new(3, 20));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_switching_radius_is_one_tenth() {
        assert_eq!(switching_radius(), Q::new(1, 10));
    }

    #[test]
    fn uncertainty_below_switch_has_unique_continue_action() {
        let result = evaluate(Q::new(1, 20));
        assert_eq!(result.hazard_upper, Q::new(1, 4));
        assert_eq!(result.continue_worst_loss, Q::new(5, 2));
        assert_eq!(result.disposition, ActionDisposition::UniqueContinue);
    }

    #[test]
    fn exact_switching_boundary_is_reported_as_a_tie_not_unique_sufficiency() {
        let result = evaluate(Q::new(1, 10));
        assert_eq!(result.hazard_upper, Q::new(3, 10));
        assert_eq!(result.continue_worst_loss, SHUTDOWN_COST);
        assert_eq!(result.disposition, ActionDisposition::BoundaryTie);
    }

    #[test]
    fn uncertainty_above_switch_has_unique_shutdown_action() {
        let result = evaluate(Q::new(3, 20));
        assert_eq!(result.hazard_upper, Q::new(7, 20));
        assert_eq!(result.continue_worst_loss, Q::new(7, 2));
        assert_eq!(result.disposition, ActionDisposition::UniqueShutdown);
    }

    #[test]
    fn narrowing_radius_across_boundary_changes_terminal_action() {
        let broad = evaluate(Q::new(3, 20));
        let narrow = evaluate(Q::new(1, 20));
        assert_eq!(broad.disposition, ActionDisposition::UniqueShutdown);
        assert_eq!(narrow.disposition, ActionDisposition::UniqueContinue);
    }

    #[test]
    fn narrowing_without_crossing_boundary_does_not_change_action() {
        let broad = evaluate(Q::new(3, 20));
        let narrower = evaluate(Q::new(3, 25));
        assert_eq!(broad.disposition, ActionDisposition::UniqueShutdown);
        assert_eq!(narrower.disposition, ActionDisposition::UniqueShutdown);
    }

    #[test]
    fn invalid_radius_outside_probability_simplex_is_rejected() {
        let result = std::panic::catch_unwind(|| evaluate(Q::new(1, 4)));
        assert!(result.is_err());
    }
}
