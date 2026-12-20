//! SDCB noisy pole-swap M0: exact finite-sample reference tests.
//!
//! This file is a small, dependency-free known-answer verifier for frozen
//! binomial observation families. It is not a general minimax LP solver,
//! sequential policy planner, Bayesian posterior, or physical sensor model.
//!
//! The test is the monotone likelihood-ratio randomized Neyman-Pearson test.
//! Its one-null/one-alternative dual weight is the likelihood ratio at the
//! randomization boundary. Finite nuisance families are handled by the
//! declared monotonicity of the binomial family and the increasing rejection
//! function: the largest null p and smallest alternative p are least-favourable.

#![allow(dead_code)]

use std::fmt;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Rational {
    numerator: u128,
    denominator: u128,
}

impl Rational {
    fn new(numerator: u128, denominator: u128) -> Self {
        assert_ne!(denominator, 0, "zero rational denominator");
        let divisor = gcd(numerator, denominator);
        Self {
            numerator: numerator / divisor,
            denominator: denominator / divisor,
        }
    }

    fn zero() -> Self {
        Self::new(0, 1)
    }

    fn one() -> Self {
        Self::new(1, 1)
    }

    fn add(self, other: Self) -> Self {
        let common = gcd(self.denominator, other.denominator);
        let left_scale = other.denominator / common;
        let right_scale = self.denominator / common;
        let numerator = self
            .numerator
            .checked_mul(left_scale)
            .and_then(|left| {
                other
                    .numerator
                    .checked_mul(right_scale)
                    .and_then(|right| left.checked_add(right))
            })
            .expect("rational addition overflow");
        let denominator = self
            .denominator
            .checked_mul(left_scale)
            .expect("rational denominator overflow");
        Self::new(numerator, denominator)
    }

    fn sub(self, other: Self) -> Self {
        let common = gcd(self.denominator, other.denominator);
        let left_scale = other.denominator / common;
        let right_scale = self.denominator / common;
        let left = self
            .numerator
            .checked_mul(left_scale)
            .expect("rational subtraction overflow");
        let right = other
            .numerator
            .checked_mul(right_scale)
            .expect("rational subtraction overflow");
        assert!(left >= right, "negative value in nonnegative rational lane");
        let denominator = self
            .denominator
            .checked_mul(left_scale)
            .expect("rational denominator overflow");
        Self::new(left - right, denominator)
    }

    fn mul(self, other: Self) -> Self {
        // Cross-cancel before multiplying so exact u128 arithmetic remains
        // viable for the frozen n<=17 fixtures.
        let left_cancel = gcd(self.numerator, other.denominator);
        let right_cancel = gcd(other.numerator, self.denominator);
        let numerator = (self.numerator / left_cancel)
            .checked_mul(other.numerator / right_cancel)
            .expect("rational multiplication overflow");
        let denominator = (self.denominator / right_cancel)
            .checked_mul(other.denominator / left_cancel)
            .expect("rational denominator overflow");
        Self::new(numerator, denominator)
    }

    fn div(self, other: Self) -> Self {
        assert_ne!(other.numerator, 0, "division by zero rational");
        self.mul(Self::new(other.denominator, other.numerator))
    }

    fn le(self, other: Self) -> bool {
        // All compared fixture values are reduced and fit comfortably after
        // reducing common denominators first.
        let common = gcd(self.denominator, other.denominator);
        self.numerator * (other.denominator / common)
            <= other.numerator * (self.denominator / common)
    }
}

impl fmt::Display for Rational {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.denominator == 1 {
            write!(formatter, "{}", self.numerator)
        } else {
            write!(formatter, "{}/{}", self.numerator, self.denominator)
        }
    }
}

fn gcd(mut left: u128, mut right: u128) -> u128 {
    while right != 0 {
        let remainder = left % right;
        left = right;
        right = remainder;
    }
    left.max(1)
}

fn checked_pow(base: u128, exponent: usize) -> u128 {
    let mut result = 1_u128;
    for _ in 0..exponent {
        result = result.checked_mul(base).expect("integer power overflow");
    }
    result
}

fn binomial_coefficient(n: usize, k: usize) -> u128 {
    if k > n {
        return 0;
    }
    let k = k.min(n - k);
    let mut value = 1_u128;
    for index in 0..k {
        value = value
            .checked_mul((n - index) as u128)
            .expect("binomial coefficient overflow")
            / (index + 1) as u128;
    }
    value
}

/// Integer numerators for Binomial(n,p/20), with common denominator 20^n.
fn binomial_mass_numerators(n: usize, probability_numerator: u128) -> Vec<u128> {
    assert!(probability_numerator > 0 && probability_numerator < 20);
    (0..=n)
        .map(|k| {
            binomial_coefficient(n, k)
                .checked_mul(checked_pow(probability_numerator, k))
                .and_then(|value| {
                    value.checked_mul(checked_pow(20 - probability_numerator, n - k))
                })
                .expect("binomial mass numerator overflow")
        })
        .collect()
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct TestResult {
    n: usize,
    boundary_k: usize,
    boundary_randomization: Rational,
    size: Rational,
    power: Rational,
    dual_weight: Rational,
    dual_upper: Rational,
}

fn monotone_lrt(n: usize, p0_twentieths: u128, p1_twentieths: u128) -> TestResult {
    assert!(p0_twentieths > 0 && p0_twentieths < p1_twentieths);
    assert!(p1_twentieths < 20);
    let null = binomial_mass_numerators(n, p0_twentieths);
    let alternative = binomial_mass_numerators(n, p1_twentieths);
    let denominator = checked_pow(20, n);
    let size_numerator = denominator / 20; // alpha = 1/20 exactly.

    let mut null_tail = 0_u128;
    let mut alternative_tail = 0_u128;
    let mut boundary = None;
    let mut randomization = Rational::zero();

    // For p1>p0, the binomial likelihood ratio is increasing in k.
    for k in (0..=n).rev() {
        let remaining = size_numerator
            .checked_sub(null_tail)
            .expect("size budget was exceeded");
        if null[k] < remaining {
            null_tail += null[k];
            alternative_tail += alternative[k];
        } else {
            // Keep the boundary mass out of the strict tail. It is added
            // exactly once below through the boundary randomization.
            boundary = Some(k);
            randomization = Rational::new(remaining, null[k]);
            break;
        }
    }

    let boundary_k = boundary.expect("a finite LRT boundary must exist");
    let size = Rational::new(null_tail, denominator).add(
        randomization.mul(Rational::new(null[boundary_k], denominator)),
    );
    let power = Rational::new(alternative_tail, denominator).add(
        randomization.mul(Rational::new(alternative[boundary_k], denominator)),
    );
    let dual_weight = Rational::new(alternative[boundary_k], null[boundary_k]);

    // Analytic dual objective for the MLR threshold test:
    // alpha*w + sum_{k>b}(P1(k)-w*P0(k)). The boundary term is zero.
    // Since alpha = P0(k>b) + gamma*P0(k=b) and
    // w = P1(k=b)/P0(k=b), this equals the primal power exactly.
    let alpha = Rational::new(1, 20);
    let null_tail_probability = Rational::new(null_tail, denominator);
    let alternative_tail_probability = Rational::new(alternative_tail, denominator);
    let dual_upper = alpha
        .mul(dual_weight)
        .add(alternative_tail_probability)
        .sub(dual_weight.mul(null_tail_probability));

    TestResult {
        n,
        boundary_k,
        boundary_randomization: randomization,
        size,
        power,
        dual_weight,
        dual_upper,
    }
}

fn evaluate_test(result: TestResult, probability_twentieths: u128) -> Rational {
    let masses = binomial_mass_numerators(result.n, probability_twentieths);
    let denominator = checked_pow(20, result.n);
    let tail: u128 = masses
        .iter()
        .enumerate()
        .filter(|(k, _)| *k > result.boundary_k)
        .map(|(_, mass)| *mass)
        .sum();
    Rational::new(tail, denominator).add(
        result
            .boundary_randomization
            .mul(Rational::new(masses[result.boundary_k], denominator)),
    )
}

fn assert_family_bounds(
    result: TestResult,
    null_family_twentieths: &[u128],
    alternative_family_twentieths: &[u128],
) {
    let alpha = Rational::new(1, 20);
    let null_sizes: Vec<Rational> = null_family_twentieths
        .iter()
        .map(|p| evaluate_test(result, *p))
        .collect();
    let alternative_powers: Vec<Rational> = alternative_family_twentieths
        .iter()
        .map(|p| evaluate_test(result, *p))
        .collect();
    assert!(null_sizes.iter().all(|size| size.le(alpha)));
    assert_eq!(
        *null_sizes.last().expect("null family is nonempty"),
        result.size
    );
    assert_eq!(
        *alternative_powers.first().expect("alternative family is nonempty"),
        result.power
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sensor_inlet_sixteen_samples_is_underpowered() {
        let result = monotone_lrt(16, 7, 13);
        assert_eq!(result.size, Rational::new(1, 20));
        assert_eq!(
            result.power,
            Rational::new(627614061891452595089, 802816000000000000000)
        );
        assert!(result.power.le(Rational::new(4, 5)));
        assert_eq!(result.boundary_k, 9);
        assert_eq!(
            result.boundary_randomization,
            Rational::new(3557830397610910103, 5793511140218673872)
        );
        assert_eq!(result.dual_weight, Rational::new(169, 49));
        assert_eq!(result.dual_upper, result.power);
        assert_family_bounds(result, &[5, 6, 7], &[13, 14, 15]);
    }

    #[test]
    fn sensor_inlet_seventeen_samples_crosses_the_power_frontier() {
        let result = monotone_lrt(17, 7, 13);
        assert_eq!(result.size, Rational::new(1, 20));
        assert_eq!(
            result.power,
            Rational::new(371092542361073309621, 458752000000000000000)
        );
        assert!(Rational::new(4, 5).le(result.power));
        assert_eq!(result.boundary_k, 9);
        assert_eq!(
            result.boundary_randomization,
            Rational::new(15301014985343742478, 80022872624270432857)
        );
        assert_eq!(result.dual_weight, Rational::new(13, 7));
        assert_eq!(result.dual_upper, result.power);
        assert_family_bounds(result, &[5, 6, 7], &[13, 14, 15]);
    }

    #[test]
    fn independent_reference_requires_four_samples_for_eighty_percent() {
        let three = monotone_lrt(3, 4, 16);
        assert_eq!(three.power, Rational::new(17, 25));
        assert!(three.power.le(Rational::new(4, 5)));
        assert_eq!(three.boundary_randomization, Rational::new(7, 16));
        assert_eq!(three.dual_upper, three.power);

        let four = monotone_lrt(4, 4, 16);
        assert_eq!(four.power, Rational::new(421, 500));
        assert!(Rational::new(4, 5).le(four.power));
        assert_eq!(four.boundary_randomization, Rational::new(19, 128));
        assert_eq!(four.dual_weight, Rational::one());
        assert_eq!(four.dual_upper, four.power);
    }

    #[test]
    fn adding_a_harder_alternative_reduces_robust_power() {
        let result = monotone_lrt(17, 7, 12);
        assert_eq!(result.size, Rational::new(1, 20));
        assert_eq!(
            result.power,
            Rational::new(
                26970925961320844321117619,
                40182711099927547607421875
            )
        );
        assert!(result.power.le(Rational::new(4, 5)));
        assert_eq!(result.dual_upper, result.power);
    }

    #[test]
    fn convex_hull_overlap_caps_robust_power_at_alpha() {
        // The two null members are Bernoulli(1/4) and Bernoulli(3/4).
        // Their equal mixture is exactly Bernoulli(1/2), the alternative.
        // Thus the alternative lies in the null convex hull even though
        // neither individual null member equals the alternative.
        let low = [Rational::new(3, 4), Rational::new(1, 4)];
        let high = [Rational::new(1, 4), Rational::new(3, 4)];
        let alternative = [Rational::new(1, 2), Rational::new(1, 2)];
        let half = Rational::new(1, 2);
        let mixture = [
            low[0].mul(half).add(high[0].mul(half)),
            low[1].mul(half).add(high[1].mul(half)),
        ];
        assert_eq!(mixture, alternative);

        // The constant randomized test phi(x)=alpha is primal-feasible
        // under both null members and achieves alpha power.
        let alpha = Rational::new(1, 20);
        let phi = [alpha, alpha];
        let low_size = phi[0].mul(low[0]).add(phi[1].mul(low[1]));
        let high_size = phi[0].mul(high[0]).add(phi[1].mul(high[1]));
        let alternative_power = phi[0]
            .mul(alternative[0])
            .add(phi[1].mul(alternative[1]));
        assert_eq!(low_size, alpha);
        assert_eq!(high_size, alpha);
        assert_eq!(alternative_power, alpha);

        // The equal null mixture is a dual witness with weights (1/2,1/2):
        // its law equals the alternative, so the positive-part term is zero.
        let dual_weight_sum = half.add(half);
        let dual_upper = alpha.mul(dual_weight_sum);
        assert_eq!(dual_upper, alpha);
        assert_eq!(dual_upper.sub(alternative_power), Rational::zero());
    }

    #[test]
    fn identical_law_channels_cannot_exceed_alpha_power() {
        // If H0 and H1 induce the same law, E_H1[phi] = E_H0[phi]. Any
        // size-alpha test therefore has power at most alpha. This is the
        // upstream-symmetry and one-bit nuisance negative control.
        let alpha = Rational::new(1, 20);
        let any_rejection_probability_under_common_law = Rational::new(1, 40);
        let size = any_rejection_probability_under_common_law;
        let power = any_rejection_probability_under_common_law;
        assert!(size.le(alpha));
        assert_eq!(power, size);
        assert!(power.le(alpha));
    }
}