//! Fixed-point outward enclosures for Gaussian threshold probabilities.
//!
//! This module certifies the declared SDCB M0 domain |z| <= 2.4 using integer
//! arithmetic, an alternating erf series, a Machin-formula pi enclosure and
//! integer square roots. It contains no libm calls and fails closed outside
//! its declared domain. The physical response means are analytic fixture
//! values from #14003, not field measurements. Gaussian sigma and offset
//! radii are synthetic.
//!
//! Run from repository root:
//!   rustc --edition=2024 --test scripts/research/sdcb_gaussian_threshold_enclosure.rs -o /tmp/sdcb-gaussian-tests
//!   /tmp/sdcb-gaussian-tests
//!   rustc --edition=2024 scripts/research/sdcb_gaussian_threshold_enclosure.rs -o /tmp/sdcb-gaussian
//!   /tmp/sdcb-gaussian

#[cfg(test)]
#[path = "sdcb_exponential_response.rs"]
mod response;

use std::fmt;

const SCALE: i128 = 1_000_000_000_000_000_000;
const MAX_ABS_Z: i128 = 2_400_000_000_000_000_000;
const MAX_ERF_ARGUMENT: i128 = 1_698_000_000_000_000_000;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Error {
    InvalidDecimal,
    InvalidInterval,
    Overflow,
    NegativeSquareRoot,
    NonPositiveDenominator,
    NegativeOffsetRadius,
    NonPointOffsetRadius,
    StandardizedArgumentOutOfRange,
    ErfArgumentOutOfRange,
}

type Exact<T> = Result<T, Error>;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Iv {
    lo: i128,
    hi: i128,
}

impl Iv {
    fn new(lo: i128, hi: i128) -> Exact<Self> {
        if lo > hi {
            return Err(Error::InvalidInterval);
        }
        Ok(Self { lo, hi })
    }

    const fn point(value: i128) -> Self {
        Self { lo: value, hi: value }
    }

    fn add(self, rhs: Self) -> Exact<Self> {
        Self::new(
            self.lo.checked_add(rhs.lo).ok_or(Error::Overflow)?,
            self.hi.checked_add(rhs.hi).ok_or(Error::Overflow)?,
        )
    }

    fn sub(self, rhs: Self) -> Exact<Self> {
        Self::new(
            self.lo.checked_sub(rhs.hi).ok_or(Error::Overflow)?,
            self.hi.checked_sub(rhs.lo).ok_or(Error::Overflow)?,
        )
    }

    fn mul(self, rhs: Self) -> Exact<Self> {
        let products = [
            self.lo.checked_mul(rhs.lo).ok_or(Error::Overflow)?,
            self.lo.checked_mul(rhs.hi).ok_or(Error::Overflow)?,
            self.hi.checked_mul(rhs.lo).ok_or(Error::Overflow)?,
            self.hi.checked_mul(rhs.hi).ok_or(Error::Overflow)?,
        ];
        let minimum = *products.iter().min().ok_or(Error::InvalidInterval)?;
        let maximum = *products.iter().max().ok_or(Error::InvalidInterval)?;
        Self::new(floor_div(minimum, SCALE)?, ceil_div(maximum, SCALE)?)
    }

    fn div(self, rhs: Self) -> Exact<Self> {
        if rhs.lo <= 0 {
            return Err(Error::NonPositiveDenominator);
        }
        let numerators = [
            self.lo.checked_mul(SCALE).ok_or(Error::Overflow)?,
            self.hi.checked_mul(SCALE).ok_or(Error::Overflow)?,
        ];
        let denominators = [rhs.lo, rhs.hi];
        let mut lower = i128::MAX;
        let mut upper = i128::MIN;
        for numerator in numerators {
            for denominator in denominators {
                lower = lower.min(floor_div(numerator, denominator)?);
                upper = upper.max(ceil_div(numerator, denominator)?);
            }
        }
        Self::new(lower, upper)
    }

    fn div_int(self, divisor: i128) -> Exact<Self> {
        if divisor <= 0 {
            return Err(Error::NonPositiveDenominator);
        }
        Self::new(floor_div(self.lo, divisor)?, ceil_div(self.hi, divisor)?)
    }

    fn scale_int(self, factor: i128) -> Exact<Self> {
        if factor < 0 {
            return Err(Error::InvalidInterval);
        }
        Self::new(
            self.lo.checked_mul(factor).ok_or(Error::Overflow)?,
            self.hi.checked_mul(factor).ok_or(Error::Overflow)?,
        )
    }
}

fn floor_div(numerator: i128, denominator: i128) -> Exact<i128> {
    if denominator <= 0 {
        return Err(Error::NonPositiveDenominator);
    }
    let quotient = numerator / denominator;
    let remainder = numerator % denominator;
    if remainder < 0 {
        quotient.checked_sub(1).ok_or(Error::Overflow)
    } else {
        Ok(quotient)
    }
}

fn ceil_div(numerator: i128, denominator: i128) -> Exact<i128> {
    if denominator <= 0 {
        return Err(Error::NonPositiveDenominator);
    }
    let quotient = numerator / denominator;
    let remainder = numerator % denominator;
    if remainder > 0 {
        quotient.checked_add(1).ok_or(Error::Overflow)
    } else {
        Ok(quotient)
    }
}

/// Parse a base-10 decimal into a fixed-point interval, rounding discarded
/// digits outwards. The supported scale is exactly 10^18.
fn parse_fixed(input: &str) -> Exact<Iv> {
    let (negative, body) = match input.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, input.strip_prefix('+').unwrap_or(input)),
    };
    if body.is_empty() {
        return Err(Error::InvalidDecimal);
    }
    let mut pieces = body.split('.');
    let whole_text = pieces.next().ok_or(Error::InvalidDecimal)?;
    let fraction_text = pieces.next().unwrap_or("");
    if pieces.next().is_some()
        || whole_text.is_empty()
        || !whole_text.bytes().all(|c| c.is_ascii_digit())
        || !fraction_text.bytes().all(|c| c.is_ascii_digit())
    {
        return Err(Error::InvalidDecimal);
    }

    let whole: i128 = whole_text.parse().map_err(|_| Error::InvalidDecimal)?;
    let kept = &fraction_text[..fraction_text.len().min(18)];
    let mut fraction_digits = kept.to_owned();
    while fraction_digits.len() < 18 {
        fraction_digits.push('0');
    }
    let fraction: i128 = if fraction_digits.is_empty() {
        0
    } else {
        fraction_digits.parse().map_err(|_| Error::InvalidDecimal)?
    };
    let base = whole
        .checked_mul(SCALE)
        .and_then(|x| x.checked_add(fraction))
        .ok_or(Error::Overflow)?;
    let discarded_nonzero = fraction_text
        .bytes()
        .skip(18)
        .any(|digit| digit != b'0');
    let upper = if discarded_nonzero {
        base.checked_add(1).ok_or(Error::Overflow)?
    } else {
        base
    };
    if negative {
        Iv::new(
            upper.checked_neg().ok_or(Error::Overflow)?,
            base.checked_neg().ok_or(Error::Overflow)?,
        )
    } else {
        Iv::new(base, upper)
    }
}

fn fixed_string(value: i128) -> String {
    if value == 0 {
        return "0".to_owned();
    }
    let negative = value < 0;
    let absolute = value.abs();
    let whole = absolute / SCALE;
    let fraction = absolute % SCALE;
    if fraction == 0 {
        return format!("{}{}", if negative { "-" } else { "" }, whole);
    }
    let mut fractional = format!("{fraction:018}");
    while fractional.ends_with('0') {
        fractional.pop();
    }
    format!(
        "{}{}.{}",
        if negative { "-" } else { "" },
        whole,
        fractional
    )
}

impl fmt::Display for Iv {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}, {}]", fixed_string(self.lo), fixed_string(self.hi))
    }
}

fn integer_sqrt(value: u128) -> u128 {
    if value < 2 {
        return value;
    }
    let mut current = value;
    let mut next = (current + 1) / 2;
    while next < current {
        current = next;
        next = (current + value / current) / 2;
    }
    current
}

fn sqrt_interval(value: Iv) -> Exact<Iv> {
    if value.lo < 0 {
        return Err(Error::NegativeSquareRoot);
    }
    let lower_radicand = (value.lo as u128)
        .checked_mul(SCALE as u128)
        .ok_or(Error::Overflow)?;
    let upper_radicand = (value.hi as u128)
        .checked_mul(SCALE as u128)
        .ok_or(Error::Overflow)?;
    let lower = integer_sqrt(lower_radicand);
    let upper_floor = integer_sqrt(upper_radicand);
    let upper = if upper_floor.checked_mul(upper_floor).ok_or(Error::Overflow)? == upper_radicand {
        upper_floor
    } else {
        upper_floor.checked_add(1).ok_or(Error::Overflow)?
    };
    Iv::new(
        i128::try_from(lower).map_err(|_| Error::Overflow)?,
        i128::try_from(upper).map_err(|_| Error::Overflow)?,
    )
}

fn reciprocal_positive(value: Iv) -> Exact<Iv> {
    if value.lo <= 0 {
        return Err(Error::NonPositiveDenominator);
    }
    let numerator = SCALE.checked_mul(SCALE).ok_or(Error::Overflow)?;
    Iv::new(
        floor_div(numerator, value.hi)?,
        ceil_div(numerator, value.lo)?,
    )
}

/// Alternating arctan(1/q) enclosure. Terms are accumulated with directed
/// fixed-point rounding; once the next term is below one scale unit, the
/// alternating-series remainder is widened by one unit in its known direction.
fn arctan_reciprocal(q: i128) -> Exact<Iv> {
    if q <= 1 {
        return Err(Error::InvalidInterval);
    }
    let mut sum = Iv::point(0);
    let mut power = q;
    for k in 0_i128..64 {
        let odd = 2_i128.checked_mul(k).and_then(|v| v.checked_add(1)).ok_or(Error::Overflow)?;
        let denominator = odd.checked_mul(power).ok_or(Error::Overflow)?;
        if denominator > SCALE {
            return if k % 2 == 0 {
                Iv::new(sum.lo, sum.hi.checked_add(1).ok_or(Error::Overflow)?)
            } else {
                Iv::new(sum.lo.checked_sub(1).ok_or(Error::Overflow)?, sum.hi)
            };
        }
        let term = Iv::new(SCALE / denominator, ceil_div(SCALE, denominator)?)?;
        sum = if k % 2 == 0 {
            sum.add(term)?
        } else {
            sum.sub(term)?
        };
        power = power
            .checked_mul(q.checked_mul(q).ok_or(Error::Overflow)?)
            .ok_or(Error::Overflow)?;
    }
    Err(Error::Overflow)
}

/// Machin's identity: pi = 16 atan(1/5) - 4 atan(1/239).
fn pi_interval() -> Exact<Iv> {
    arctan_reciprocal(5)?
        .scale_int(16)?
        .sub(arctan_reciprocal(239)?.scale_int(4)?)
}

#[derive(Clone, Copy, Debug)]
struct NormalConstants {
    inverse_sqrt_two: Iv,
    inverse_sqrt_pi: Iv,
}

fn normal_constants() -> Exact<NormalConstants> {
    let half = Iv::point(SCALE / 2);
    let inverse_sqrt_two = sqrt_interval(half)?;
    let sqrt_pi = sqrt_interval(pi_interval()?)?;
    let inverse_sqrt_pi = reciprocal_positive(sqrt_pi)?;
    Ok(NormalConstants {
        inverse_sqrt_two,
        inverse_sqrt_pi,
    })
}

/// Enclose erf(x) for 0 <= x <= 1.698. The ratio of consecutive term
/// magnitudes is x^2*(2n+1)/((n+1)*(2n+3)), which is < 1 throughout this
/// domain. The partial sum through n=31 is a lower bound and through n=32
/// is an upper bound. Terms are updated by a ratio recurrence to avoid
/// overflow from directly forming large powers and factorials.
fn erf_nonnegative(x: Iv, inverse_sqrt_pi: Iv) -> Exact<Iv> {
    if x.lo < 0 || x.hi > MAX_ERF_ARGUMENT {
        return Err(Error::ErfArgumentOutOfRange);
    }
    let x_squared = x.mul(x)?;
    let mut term = x;
    let mut lower_sum = 0_i128;
    let mut upper_sum = 0_i128;

    for n in 0_i128..=32 {
        let odd = n.checked_mul(2).and_then(|v| v.checked_add(1)).ok_or(Error::Overflow)?;

        if n <= 31 {
            lower_sum = if n % 2 == 0 {
                lower_sum.checked_add(term.lo).ok_or(Error::Overflow)?
            } else {
                lower_sum.checked_sub(term.hi).ok_or(Error::Overflow)?
            };
        }
        upper_sum = if n % 2 == 0 {
            upper_sum.checked_add(term.hi).ok_or(Error::Overflow)?
        } else {
            upper_sum.checked_sub(term.lo).ok_or(Error::Overflow)?
        };

        if n < 32 {
            let ratio_denominator = (n + 1)
                .checked_mul(odd + 2)
                .ok_or(Error::Overflow)?;
            term = term
                .mul(x_squared)?
                .scale_int(odd)?
                .div_int(ratio_denominator)?;
        }
    }

    let series = Iv::new(lower_sum, upper_sum)?;
    series.mul(inverse_sqrt_pi)?.scale_int(2)
}

fn normal_cdf_point(z: i128, constants: NormalConstants) -> Exact<Iv> {
    if z < -MAX_ABS_Z || z > MAX_ABS_Z {
        return Err(Error::StandardizedArgumentOutOfRange);
    }
    if z < 0 {
        let positive = normal_cdf_point(z.checked_neg().ok_or(Error::Overflow)?, constants)?;
        return Iv::new(
            SCALE.checked_sub(positive.hi).ok_or(Error::Overflow)?,
            SCALE.checked_sub(positive.lo).ok_or(Error::Overflow)?,
        );
    }
    let erf_argument = Iv::point(z).mul(constants.inverse_sqrt_two)?;
    let erf_value = erf_nonnegative(erf_argument, constants.inverse_sqrt_pi)?;
    Iv::point(SCALE).add(erf_value)?.div_int(2)
}

/// Monotonicity of Phi lets the interval endpoints enclose the complete input
/// interval without sampling its interior.
fn normal_cdf_enclose(z: Iv, constants: NormalConstants) -> Exact<Iv> {
    let lower = normal_cdf_point(z.lo, constants)?;
    let upper = normal_cdf_point(z.hi, constants)?;
    Iv::new(lower.lo, upper.hi)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct GaussianPair {
    null_worst_case_probability: Iv,
    alternative_worst_case_probability: Iv,
    null_standardized_mean: Iv,
    alternative_standardized_mean: Iv,
    provably_separated: bool,
}

/// For the one-sided event X=1[Y>threshold], compute least-favourable
/// Bernoulli probabilities under a persistent episode-level offset b:
///
///   p0* = Phi((mean_null + B - threshold) / sigma)
///   p1* = Phi((mean_alt  - B - threshold) / sigma)
///
/// The same b is fixed throughout an episode. This function does not redraw
/// b per observation or replace it with a marginal iid mixture.
fn gaussian_worst_case_pair(
    mean_null: Iv,
    mean_alternative: Iv,
    threshold: Iv,
    sigma: Iv,
    offset_radius: Iv,
    constants: NormalConstants,
) -> Exact<GaussianPair> {
    if offset_radius.lo < 0 {
        return Err(Error::NegativeOffsetRadius);
    }
    if offset_radius.lo != offset_radius.hi {
        return Err(Error::NonPointOffsetRadius);
    }
    if sigma.lo <= 0 {
        return Err(Error::NonPositiveDenominator);
    }
    let null_z = mean_null.add(offset_radius)?.sub(threshold)?.div(sigma)?;
    let alternative_z = mean_alternative.sub(offset_radius)?.sub(threshold)?.div(sigma)?;
    let null_probability = normal_cdf_enclose(null_z, constants)?;
    let alternative_probability = normal_cdf_enclose(alternative_z, constants)?;
    Ok(GaussianPair {
        null_worst_case_probability: null_probability,
        alternative_worst_case_probability: alternative_probability,
        null_standardized_mean: null_z,
        alternative_standardized_mean: alternative_z,
        provably_separated: null_probability.hi < alternative_probability.lo,
    })
}

fn fixture_means() -> Exact<(Iv, Iv, Iv)> {
    let mean_a = parse_fixed("0.864664716763387308106000505028")?;
    let mean_b = parse_fixed("0.117503097415404597135107856771")?;
    let threshold = parse_fixed("0.4910839070893959526205541808995")?;
    Ok((mean_a, mean_b, threshold))
}

fn print_case(label: &str, radius: &str, constants: NormalConstants) -> Exact<()> {
    let (mean_a, mean_b, threshold) = fixture_means()?;
    let sigma = parse_fixed("0.5")?;
    let radius = parse_fixed(radius)?;
    let pair = gaussian_worst_case_pair(
        mean_b, mean_a, threshold, sigma, radius, constants,
    )?;
    println!(
        "{label}: B={radius}; p0*={}; p1*={}; z0={}; z1={}; separated={}",
        pair.null_worst_case_probability,
        pair.alternative_worst_case_probability,
        pair.null_standardized_mean,
        pair.alternative_standardized_mean,
        pair.provably_separated
    );
    Ok(())
}

fn main() {
    match normal_constants().and_then(|constants| {
        print_case("nominal", "0", constants)?;
        print_case("moderate-offset", "0.1", constants)?;
        print_case("near-boundary", "0.373580809673991355", constants)?;
        print_case("beyond-boundary", "0.4", constants)
    }) {
        Ok(()) => {}
        Err(error) => {
            eprintln!("SDCB Gaussian enclosure failed closed: {error:?}");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_contains_decimal(enclosure: Iv, expected: &str) {
        let reference = parse_fixed(expected).expect("valid reference decimal");
        assert!(
            enclosure.lo <= reference.lo && reference.hi <= enclosure.hi,
            "enclosure {enclosure} did not contain reference {reference}"
        );
    }

    fn pair_for(radius: &str) -> GaussianPair {
        let (mean_a, mean_b, threshold) = fixture_means().unwrap();
        gaussian_worst_case_pair(
            mean_b,
            mean_a,
            threshold,
            parse_fixed("0.5").unwrap(),
            parse_fixed(radius).unwrap(),
            normal_constants().unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn pi_and_normalizing_constants_are_enclosed() {
        let pi = pi_interval().unwrap();
        assert_contains_decimal(pi, "3.141592653589793238462643383279");
        assert!(normal_constants().is_ok());
    }

    #[test]
    fn cdf_encloses_independent_high_precision_reference_values() {
        let constants = normal_constants().unwrap();
        let positive_z = parse_fixed("0.747161619347982710970892648257").unwrap();
        let negative_z = parse_fixed("-0.747161619347982710970892648257").unwrap();
        assert_contains_decimal(
            normal_cdf_enclose(parse_fixed("2").unwrap(), constants).unwrap(),
            "0.97724986805182079279971736283346656252822377629832",
        );
        assert_contains_decimal(
            normal_cdf_enclose(parse_fixed("-2").unwrap(), constants).unwrap(),
            "0.02275013194817920720028263716653343747177622370168",
        );
        assert_contains_decimal(
            normal_cdf_enclose(parse_fixed("2.4").unwrap(), constants).unwrap(),
            "0.99180246407540387055561305967893076006037074243166",
        );
        assert_contains_decimal(
            normal_cdf_enclose(parse_fixed("-2.4").unwrap(), constants).unwrap(),
            "0.00819753592459612944438694032106923993962925756834",
        );
        assert_contains_decimal(
            normal_cdf_enclose(positive_z, constants).unwrap(),
            "0.77251699568382277212982419548632039468583243522374",
        );
        assert_contains_decimal(
            normal_cdf_enclose(negative_z, constants).unwrap(),
            "0.22748300431617722787017580451367960531416756477626",
        );
    }

    #[test]
    fn central_domain_grid_is_monotone_and_symmetric() {
        let constants = normal_constants().unwrap();
        let mut previous: Option<Iv> = None;

        // 4,801 deterministic points from -2.4 through +2.4 in steps of 0.001.
        for milli in -2_400_i128..=2_400_i128 {
            let z = milli.checked_mul(SCALE).unwrap() / 1_000;
            let current = normal_cdf_enclose(Iv::point(z), constants).unwrap();

            if let Some(previous) = previous {
                assert!(previous.lo <= current.lo, "lower CDF bound decreased at z={milli}/1000");
                assert!(previous.hi <= current.hi, "upper CDF bound decreased at z={milli}/1000");
            }

            let mirrored = normal_cdf_enclose(Iv::point(-z), constants).unwrap();
            assert_eq!(current.lo, SCALE - mirrored.hi);
            assert_eq!(current.hi, SCALE - mirrored.lo);
            previous = Some(current);
        }
    }

    #[test]
    fn response_anchor_matches_the_frozen_sensor_inlet_step_values() {
        let world_a = response::FirstOrderResponseOu::new(0.25, 9.0, 0.25).unwrap();
        let world_b = response::FirstOrderResponseOu::new(4.0, 144.0, 4.0).unwrap();
        let a = world_a.normalized_step_response(0.5).unwrap();
        let b = world_b.normalized_step_response(0.5).unwrap();
        assert!((a - 0.864664716763387308106000505028_f64).abs() < 2.0e-15);
        assert!((b - 0.117503097415404597135107856771_f64).abs() < 2.0e-15);
    }

    #[test]
    fn nominal_and_moderate_shared_offsets_remain_separated() {
        let nominal = pair_for("0");
        assert!(nominal.provably_separated);
        assert_contains_decimal(
            nominal.null_worst_case_probability,
            "0.22748300431617722787017580451367960531416756477626",
        );
        assert_contains_decimal(
            nominal.alternative_worst_case_probability,
            "0.77251699568382277212982419548632039468583243522374",
        );

        let moderate = pair_for("0.1");
        assert!(moderate.provably_separated);
        assert_contains_decimal(
            moderate.null_worst_case_probability,
            "0.29213385087412270010943348139936339222593681263059",
        );
        assert_contains_decimal(
            moderate.alternative_worst_case_probability,
            "0.70786614912587729989056651860063660777406318736941",
        );
    }

    #[test]
    fn shared_offset_boundary_is_half_the_frozen_response_gap() {
        let (mean_a, mean_b, _) = fixture_means().unwrap();
        let boundary = mean_a
            .sub(mean_b)
            .unwrap()
            .div(Iv::point(2 * SCALE))
            .unwrap();
        assert_contains_decimal(boundary, "0.3735808096739913554854463241285");

        let at_boundary = pair_for("0.373580809673991355");
        assert!(!at_boundary.provably_separated);
        assert_contains_decimal(at_boundary.null_worst_case_probability, "0.5");
        assert_contains_decimal(at_boundary.alternative_worst_case_probability, "0.5");

        let beyond = pair_for("0.4");
        assert!(!beyond.provably_separated);
        assert_contains_decimal(
            beyond.null_worst_case_probability,
            "0.52106965956983127521350408784489610536169586319413",
        );
        assert_contains_decimal(
            beyond.alternative_worst_case_probability,
            "0.47893034043016872478649591215510389463830413680587",
        );
    }

    #[test]
    fn identical_observation_laws_never_claim_separation() {
        let (mean_a, _, threshold) = fixture_means().unwrap();
        let pair = gaussian_worst_case_pair(
            mean_a,
            mean_a,
            threshold,
            parse_fixed("0.5").unwrap(),
            parse_fixed("0").unwrap(),
            normal_constants().unwrap(),
        )
        .unwrap();
        assert!(!pair.provably_separated);
        assert!(pair.null_worst_case_probability.hi >= pair.alternative_worst_case_probability.lo);
    }

    #[test]
    fn unsupported_tail_and_invalid_noise_fail_closed() {
        let constants = normal_constants().unwrap();
        assert_eq!(
            normal_cdf_enclose(parse_fixed("2.41").unwrap(), constants),
            Err(Error::StandardizedArgumentOutOfRange)
        );
        let (mean_a, mean_b, threshold) = fixture_means().unwrap();
        assert_eq!(
            gaussian_worst_case_pair(
                mean_b,
                mean_a,
                threshold,
                parse_fixed("0").unwrap(),
                parse_fixed("0").unwrap(),
                constants,
            ),
            Err(Error::NonPositiveDenominator)
        );
    }

    #[test]
    fn non_point_and_negative_offset_contracts_are_rejected() {
        let (mean_a, mean_b, threshold) = fixture_means().unwrap();
        let constants = normal_constants().unwrap();
        assert_eq!(
            gaussian_worst_case_pair(
                mean_b,
                mean_a,
                threshold,
                parse_fixed("0.5").unwrap(),
                Iv::new(0, 1).unwrap(),
                constants,
            ),
            Err(Error::NonPointOffsetRadius)
        );
        assert_eq!(
            gaussian_worst_case_pair(
                mean_b,
                mean_a,
                threshold,
                parse_fixed("0.5").unwrap(),
                parse_fixed("-0.1").unwrap(),
                constants,
            ),
            Err(Error::NegativeOffsetRadius)
        );
    }
}