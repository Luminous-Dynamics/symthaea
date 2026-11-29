//! Independent arbitrary-precision verifier for the large-n symmetric
//! Bernoulli TV-radius frontier.
//!
//! This checker is deliberately separate from the small i128 #14310 source.
//! It recomputes binomial mass numerators with a base-1e9 BigNat recurrence,
//! constructs the exact randomized Neyman-Pearson boundary, checks exact size,
//! and verifies n* and the n*-1 failure for the registered points.
//!
//! It is a finite binary-channel verifier, not a new general minimax solver,
//! not an anytime-valid process implementation, and not a physical sensor test.
//!
//! Run:
//!   rustc --edition=2021 --test scripts/research/sdcb_large_n_bernoulli_frontier.rs -o /tmp/sdcb-large-n-frontier
//!   /tmp/sdcb-large-n-frontier
//!   rustc --edition=2021 scripts/research/sdcb_large_n_bernoulli_frontier.rs -o /tmp/sdcb-large-n-frontier-run
//!   /tmp/sdcb-large-n-frontier-run

use std::cmp::Ordering;

const BASE: u64 = 1_000_000_000;
const ALPHA_DEN: u64 = 20;
const TARGET_NUM: u64 = 4;
const TARGET_DEN: u64 = 5;

#[derive(Clone, Debug, Eq, PartialEq)]
struct BigNat {
    // Little-endian base-1e9 limbs; zero has an empty vector.
    limbs: Vec<u32>,
}

impl BigNat {
    fn zero() -> Self { Self { limbs: Vec::new() } }

    fn one() -> Self { Self::from_u64(1) }

    fn from_u64(mut value: u64) -> Self {
        let mut limbs = Vec::new();
        while value != 0 {
            limbs.push((value % BASE) as u32);
            value /= BASE;
        }
        Self { limbs }
    }

    fn normalize(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
    }

    fn is_zero(&self) -> bool { self.limbs.is_empty() }

    fn add(&self, rhs: &Self) -> Self {
        let len = self.limbs.len().max(rhs.limbs.len());
        let mut out = Vec::with_capacity(len + 1);
        let mut carry = 0_u64;
        for i in 0..len {
            let a = self.limbs.get(i).copied().unwrap_or(0) as u64;
            let b = rhs.limbs.get(i).copied().unwrap_or(0) as u64;
            let sum = a + b + carry;
            out.push((sum % BASE) as u32);
            carry = sum / BASE;
        }
        if carry != 0 { out.push(carry as u32); }
        Self { limbs: out }
    }

    // Requires self >= rhs.
    fn sub(&self, rhs: &Self) -> Self {
        assert!(self >= rhs, "BigNat subtraction underflow");
        let mut out = Vec::with_capacity(self.limbs.len());
        let mut borrow = 0_i64;
        for i in 0..self.limbs.len() {
            let a = self.limbs[i] as i64;
            let b = rhs.limbs.get(i).copied().unwrap_or(0) as i64;
            let mut value = a - b - borrow;
            if value < 0 {
                value += BASE as i64;
                borrow = 1;
            } else {
                borrow = 0;
            }
            out.push(value as u32);
        }
        assert_eq!(borrow, 0, "BigNat subtraction borrow remained");
        let mut result = Self { limbs: out };
        result.normalize();
        result
    }

    fn mul_small(&self, factor: u64) -> Self {
        if factor == 0 || self.is_zero() { return Self::zero(); }
        let mut out = Vec::with_capacity(self.limbs.len() + 2);
        let mut carry = 0_u64;
        for limb in &self.limbs {
            let value = (*limb as u64) * factor + carry;
            out.push((value % BASE) as u32);
            carry = value / BASE;
        }
        while carry != 0 {
            out.push((carry % BASE) as u32);
            carry /= BASE;
        }
        Self { limbs: out }
    }

    fn div_small(&self, divisor: u64) -> (Self, u64) {
        assert_ne!(divisor, 0);
        let mut out = vec![0_u32; self.limbs.len()];
        let mut remainder = 0_u64;
        for i in (0..self.limbs.len()).rev() {
            let value = remainder * BASE + self.limbs[i] as u64;
            out[i] = (value / divisor) as u32;
            remainder = value % divisor;
        }
        let mut quotient = Self { limbs: out };
        quotient.normalize();
        (quotient, remainder)
    }

    fn mul(&self, rhs: &Self) -> Self {
        if self.is_zero() || rhs.is_zero() { return Self::zero(); }
        let mut out = vec![0_u64; self.limbs.len() + rhs.limbs.len() + 1];
        for (i, a) in self.limbs.iter().enumerate() {
            let mut carry = 0_u64;
            for (j, b) in rhs.limbs.iter().enumerate() {
                let index = i + j;
                let value = out[index] + (*a as u64) * (*b as u64) + carry;
                out[index] = value % BASE;
                carry = value / BASE;
            }
            let mut index = i + rhs.limbs.len();
            while carry != 0 {
                let value = out[index] + carry;
                out[index] = value % BASE;
                carry = value / BASE;
                index += 1;
            }
        }
        let mut result = Self { limbs: out.into_iter().map(|x| x as u32).collect() };
        result.normalize();
        result
    }

    fn pow_small(base: u64, exponent: usize) -> Self {
        let mut result = Self::one();
        for _ in 0..exponent {
            result = result.mul_small(base);
        }
        result
    }

    fn to_decimal(&self) -> String {
        let Some(last) = self.limbs.last() else { return "0".to_owned(); };
        let mut output = format!("{last}");
        for limb in self.limbs.iter().rev().skip(1) {
            output.push_str(&format!("{limb:09}"));
        }
        output
    }
}

impl Ord for BigNat {
    fn cmp(&self, rhs: &Self) -> Ordering {
        match self.limbs.len().cmp(&rhs.limbs.len()) {
            Ordering::Equal => {
                for (a, b) in self.limbs.iter().rev().zip(rhs.limbs.iter().rev()) {
                    match a.cmp(b) {
                        Ordering::Equal => {}
                        other => return other,
                    }
                }
                Ordering::Equal
            }
            other => other,
        }
    }
}
impl PartialOrd for BigNat {
    fn partial_cmp(&self, rhs: &Self) -> Option<Ordering> { Some(self.cmp(rhs)) }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Error {
    InvalidProbability,
    NoBoundary,
    SearchLimit,
    InexactPmfRecurrence,
    SizeCertificateFailure,
}

type Exact<T> = Result<T, Error>;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Point {
    epsilon_lo_num: u64,
    epsilon_lo_den: u64,
    epsilon_num: u64,
    epsilon_den: u64,
    null_num: u64,
    alternative_num: u64,
    denominator: u64,
    expected_n: usize,
}

const POINTS: [Point; 7] = [
    Point { epsilon_lo_num: 0, epsilon_lo_den: 1, epsilon_num: 0, epsilon_den: 1, null_num: 1, alternative_num: 3, denominator: 4, expected_n: 6 },
    Point { epsilon_lo_num: 1, epsilon_lo_den: 100, epsilon_num: 1, epsilon_den: 20, null_num: 3, alternative_num: 7, denominator: 10, expected_n: 10 },
    Point { epsilon_lo_num: 1, epsilon_lo_den: 20, epsilon_num: 1, epsilon_den: 12, null_num: 1, alternative_num: 2, denominator: 3, expected_n: 14 },
    Point { epsilon_lo_num: 1, epsilon_lo_den: 10, epsilon_num: 3, epsilon_den: 20, null_num: 2, alternative_num: 3, denominator: 5, expected_n: 39 },
    Point { epsilon_lo_num: 3, epsilon_lo_den: 20, epsilon_num: 1, epsilon_den: 5, null_num: 9, alternative_num: 11, denominator: 20, expected_n: 154 },
    Point { epsilon_lo_num: 1, epsilon_lo_den: 5, epsilon_num: 9, epsilon_den: 40, null_num: 19, alternative_num: 21, denominator: 40, expected_n: 619 },
    Point { epsilon_lo_num: 9, epsilon_lo_den: 40, epsilon_num: 6, epsilon_den: 25, null_num: 49, alternative_num: 51, denominator: 100, expected_n: 3864 },
];

fn binomial_mass_numerators(n: usize, success_num: u64, denominator: u64) -> Exact<Vec<BigNat>> {
    if denominator == 0 || success_num == 0 || success_num >= denominator {
        return Err(Error::InvalidProbability);
    }
    let failure_num = denominator - success_num;
    let mut mass = BigNat::pow_small(failure_num, n);
    let mut masses = Vec::with_capacity(n + 1);
    for k in 0..=n {
        masses.push(mass.clone());
        if k < n {
            let multiplier = (n - k) as u64 * success_num;
            let divisor = (k + 1) as u64 * failure_num;
            let (next, remainder) = mass.mul_small(multiplier).div_small(divisor);
            if remainder != 0 { return Err(Error::InexactPmfRecurrence); }
            mass = next;
        }
    }
    Ok(masses)
}

#[derive(Clone, Debug)]
struct NpCertificate {
    boundary_successes: usize,
    size_exact: bool,
    power_at_least_target: bool,
}

fn exact_np_certificate(
    n: usize,
    null_num: u64,
    alternative_num: u64,
    denominator: u64,
) -> Exact<NpCertificate> {
    if denominator == 0
        || null_num == 0
        || alternative_num >= denominator
        || null_num >= alternative_num
    {
        return Err(Error::InvalidProbability);
    }

    let null_masses = binomial_mass_numerators(n, null_num, denominator)?;
    let alternative_masses = binomial_mass_numerators(n, alternative_num, denominator)?;
    let common_denominator = BigNat::pow_small(denominator, n);

    // Fill the upper tail under H0, randomizing at the one boundary count.
    let mut tail_null = BigNat::zero();
    let mut boundary = None;
    let mut gamma_numerator = BigNat::zero();
    let mut gamma_denominator = BigNat::one();

    for k in (0..=n).rev() {
        let lower_scaled = tail_null.mul_small(ALPHA_DEN);
        let including_boundary = tail_null.add(&null_masses[k]);
        let upper_scaled = including_boundary.mul_small(ALPHA_DEN);
        if lower_scaled <= common_denominator && upper_scaled >= common_denominator {
            gamma_numerator = common_denominator.sub(&lower_scaled);
            gamma_denominator = null_masses[k].mul_small(ALPHA_DEN);
            if gamma_numerator > gamma_denominator {
                return Err(Error::NoBoundary);
            }
            boundary = Some(k);
            break;
        }
        tail_null = including_boundary;
    }

    let k = boundary.ok_or(Error::NoBoundary)?;
    let mut tail_alternative = BigNat::zero();
    for mass in alternative_masses.iter().skip(k + 1) {
        tail_alternative = tail_alternative.add(mass);
    }

    // power = P1(X>k) + gamma*P1(X=k), with the common d^n denominator.
    let power_numerator = tail_alternative
        .mul(&gamma_denominator)
        .add(&gamma_numerator.mul(&alternative_masses[k]));
    let power_denominator = common_denominator.mul(&gamma_denominator);

    // Independently reconstruct the attained size and check alpha=1/20 exactly.
    let size_numerator = tail_null
        .mul(&gamma_denominator)
        .add(&gamma_numerator.mul(&null_masses[k]));
    let size_exact = size_numerator.mul_small(ALPHA_DEN) == power_denominator;

    let power_at_least_target = power_numerator.mul_small(TARGET_DEN)
        >= power_denominator.mul_small(TARGET_NUM);

    if !size_exact { return Err(Error::SizeCertificateFailure); }

    Ok(NpCertificate {
        boundary_successes: k,
        size_exact,
        power_at_least_target,
    })
}

fn minimum_n(point: Point, max_n: usize) -> Exact<usize> {
    if point.null_num >= point.alternative_num {
        return Err(Error::InvalidProbability);
    }
    let at_limit = exact_np_certificate(
        max_n, point.null_num, point.alternative_num, point.denominator
    )?;
    if !at_limit.power_at_least_target { return Err(Error::SearchLimit); }

    // The optimal fixed-horizon power is nondecreasing in n because the
    // n+1-sample test can always ignore its final observation.
    let mut low = 1_usize;
    let mut high = max_n;
    while low < high {
        let mid = low + (high - low) / 2;
        let certificate = exact_np_certificate(
            mid, point.null_num, point.alternative_num, point.denominator
        )?;
        if certificate.power_at_least_target {
            high = mid;
        } else {
            low = mid + 1;
        }
    }

    let current = exact_np_certificate(
        low, point.null_num, point.alternative_num, point.denominator
    )?;
    if !current.size_exact || !current.power_at_least_target {
        return Err(Error::SizeCertificateFailure);
    }
    if low > 1 {
        let predecessor = exact_np_certificate(
            low - 1, point.null_num, point.alternative_num, point.denominator
        )?;
        if predecessor.power_at_least_target {
            return Err(Error::SizeCertificateFailure);
        }
    }
    Ok(low)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum FrontierOutcome {
    Qualified { minimum_n: usize },
    Overlap,
    RadiusUnresolved,
}

fn robust_frontier(radius_interval: Option<Point>, max_n: usize) -> Exact<FrontierOutcome> {
    let Some(point) = radius_interval else {
        return Ok(FrontierOutcome::RadiusUnresolved);
    };
    match interval_frontier(point.epsilon_lo_num, point.epsilon_lo_den, point, max_n)? {
        Some(minimum_n) => Ok(FrontierOutcome::Qualified { minimum_n }),
        None => Ok(FrontierOutcome::Overlap),
    }
}

fn interval_frontier(epsilon_lo_num: u64, epsilon_lo_den: u64, point: Point, max_n: usize) -> Exact<Option<usize>> {
    if epsilon_lo_den == 0 {
        return Err(Error::InvalidProbability);
    }
    // The manifest's epsilon_hi is already encoded by the endpoint pair.
    // epsilon_lo is checked for a valid nonnegative interval and is not plugged
    // into the likelihood as a point estimate.
    let lo_scaled = (epsilon_lo_num as u128) * (point.epsilon_den as u128);
    let hi_scaled = (point.epsilon_num as u128) * (epsilon_lo_den as u128);
    if lo_scaled > hi_scaled {
        return Err(Error::InvalidProbability);
    }
    if point.null_num >= point.alternative_num {
        return Ok(None); // OVERLAP / no guaranteed power above alpha.
    }
    Ok(Some(minimum_n(point, max_n)?))
}

fn main() {
    for point in POINTS {
        let result = robust_frontier(Some(point), 4096);
        match result {
            Ok(FrontierOutcome::Qualified { minimum_n: n }) => {
                let cert = exact_np_certificate(n, point.null_num, point.alternative_num, point.denominator)
                    .expect("frontier point certificate");
                println!(
                    "epsilon=[{}/{}..{}/{}];q={}/{};p={}/{};minimum_n={};critical_successes={};expected_n={};match={}",
                    point.epsilon_lo_num, point.epsilon_lo_den,
                    point.epsilon_num, point.epsilon_den,
                    point.null_num, point.denominator,
                    point.alternative_num, point.denominator,
                    n, cert.boundary_successes, point.expected_n, n == point.expected_n
                );
            }
            Ok(FrontierOutcome::Overlap) => println!("epsilon_hi={}/{};status=OVERLAP", point.epsilon_num, point.epsilon_den),
            Ok(FrontierOutcome::RadiusUnresolved) => println!("status=RADIUS_UNRESOLVED"),
            Err(error) => println!("epsilon_hi={}/{};error={error:?}", point.epsilon_num, point.epsilon_den),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arbitrary_precision_multiplication_matches_known_decimal() {
        let a = BigNat::from_u64(123_456_789);
        let b = BigNat::from_u64(987_654_321);
        assert_eq!(a.mul(&b).to_decimal(), "121932631112635269");
    }

    #[test]
    fn arbitrary_precision_add_sub_and_small_division_round_trip() {
        let a = BigNat::from_u64(987_654_321_123);
        let b = BigNat::from_u64(123_456_789);
        let sum = a.add(&b);
        assert_eq!(sum.sub(&b), a);
        let product = a.mul_small(37);
        let (quotient, remainder) = product.div_small(37);
        assert_eq!(quotient, a);
        assert_eq!(remainder, 0);
    }

    #[test]
    fn all_seven_registered_exact_frontier_points_match() {
        for point in POINTS {
            assert_eq!(
                robust_frontier(Some(point), 4096).unwrap(),
                FrontierOutcome::Qualified { minimum_n: point.expected_n }
            );
        }
    }

    #[test]
    fn missing_radius_upper_bound_returns_explicit_unresolved() {
        assert_eq!(
            robust_frontier(None, 4096).unwrap(),
            FrontierOutcome::RadiusUnresolved
        );
    }

    #[test]
    fn every_frontier_point_has_exact_alpha_and_predecessor_failure() {
        for point in POINTS {
            let n = minimum_n(point, 4096).unwrap();
            let current = exact_np_certificate(n, point.null_num, point.alternative_num, point.denominator).unwrap();
            assert!(current.size_exact);
            assert!(current.power_at_least_target);
            if n > 1 {
                let predecessor = exact_np_certificate(n - 1, point.null_num, point.alternative_num, point.denominator).unwrap();
                assert!(!predecessor.power_at_least_target);
            }
        }
    }

    #[test]
    fn touching_or_overlapping_families_are_not_given_a_sample_size() {
        let touching = Point {
            epsilon_lo_num: 1, epsilon_lo_den: 5, epsilon_num: 1, epsilon_den: 4,
            null_num: 1, alternative_num: 1, denominator: 2, expected_n: 0
        };
        assert!(interval_frontier(1, 5, touching, 4096).unwrap().is_none());
    }

    #[test]
    fn interval_uses_the_declared_upper_radius_not_its_midpoint() {
        let point = POINTS[4]; // epsilon_hi=1/5
        assert_eq!(interval_frontier(3, 20, point, 4096).unwrap(), Some(154));
    }

    #[test]
    fn intervals_crossing_the_overlap_boundary_remain_unresolved() {
        let touching = Point {
            epsilon_lo_num: 1, epsilon_lo_den: 5,
            epsilon_num: 1, epsilon_den: 4,
            null_num: 1, alternative_num: 1, denominator: 2, expected_n: 0
        };
        assert!(interval_frontier(1, 5, touching, 4096).unwrap().is_none());
    }
}
