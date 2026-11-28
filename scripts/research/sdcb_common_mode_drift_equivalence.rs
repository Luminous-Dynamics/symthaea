//! Exact structural-identifiability controls for common-mode sensor drift.
//!
//! This fixture proves two finite integer observation-law equivalences:
//! 1. a real measurand shift seen by every stable sensor vs a common sensor-mode
//!    offset proportional to each known sensor gain;
//! 2. two faulty channels on one unchanged latent signal vs one faulty channel
//!    on a shifted latent signal.
//!
//! Sensor-only paths are identical within each pair. A separate reference can
//! break the first equivalence only if its persistent episode offset interval
//! is narrow enough. This is a mathematical challenge fixture, not a detector,
//! field-data result, physical calibration, or causal claim about a real fleet.
//!
//! Run from the repository root:
//!   rustc --edition=2024 --test scripts/research/sdcb_common_mode_drift_equivalence.rs -o /tmp/sdcb-drift-equivalence-tests
//!   /tmp/sdcb-drift-equivalence-tests
//!   rustc --edition=2024 scripts/research/sdcb_common_mode_drift_equivalence.rs -o /tmp/sdcb-drift-equivalence
//!   /tmp/sdcb-drift-equivalence

use std::fmt;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Error {
    EmptyTrajectory,
    EmptyChannels,
    LengthMismatch,
    NonPositiveGain,
    NegativeReferenceOffsetRadius,
    Overflow,
}

type Exact<T> = Result<T, Error>;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ReferenceDisposition {
    Separates,
    OverlapOrUnresolved,
}

impl fmt::Display for ReferenceDisposition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Separates => write!(f, "REFERENCE_SEPARATES"),
            Self::OverlapOrUnresolved => write!(f, "REFERENCE_OVERLAP_OR_UNRESOLVED"),
        }
    }
}

/// Build rows of raw sensor observations from latent values and normalized
/// per-channel offsets. Gains and offsets are known integer fixture values.
fn observations(
    latent: &[i64],
    gains: &[i64],
    normalized_offsets: &[i64],
) -> Exact<Vec<Vec<i64>>> {
    if latent.is_empty() {
        return Err(Error::EmptyTrajectory);
    }
    if gains.is_empty() {
        return Err(Error::EmptyChannels);
    }
    if gains.len() != normalized_offsets.len() {
        return Err(Error::LengthMismatch);
    }
    if gains.iter().any(|gain| *gain <= 0) {
        return Err(Error::NonPositiveGain);
    }

    let mut rows = Vec::with_capacity(latent.len());
    for latent_value in latent {
        let mut row = Vec::with_capacity(gains.len());
        for (gain, offset) in gains.iter().zip(normalized_offsets) {
            let normalized = latent_value.checked_add(*offset).ok_or(Error::Overflow)?;
            row.push(normalized.checked_mul(*gain).ok_or(Error::Overflow)?);
        }
        rows.push(row);
    }
    Ok(rows)
}

/// World P: the physical measurand changes by shift; sensors remain stable.
fn physical_shift_world(
    latent: &[i64],
    shift: i64,
    gains: &[i64],
) -> Exact<Vec<Vec<i64>>> {
    let shifted: Vec<i64> = latent
        .iter()
        .map(|value| value.checked_add(shift).ok_or(Error::Overflow))
        .collect::<Exact<_>>()?;
    observations(&shifted, gains, &vec![0; gains.len()])
}

/// World S: the measurand remains unchanged; every sensor has a common-mode
/// normalized offset equal to the same episode-level shift.
fn common_sensor_mode_world(
    latent: &[i64],
    shift: i64,
    gains: &[i64],
) -> Exact<Vec<Vec<i64>>> {
    observations(latent, gains, &vec![shift; gains.len()])
}

/// Persistent reference offset b is fixed for the whole episode and lies in
/// [-radius,+radius]. The two reference-path families differ by a constant
/// shift; they intersect exactly when |shift| <= 2*radius.
fn reference_families_overlap(shift: i64, radius: i64) -> Exact<bool> {
    if radius < 0 {
        return Err(Error::NegativeReferenceOffsetRadius);
    }
    let magnitude = shift.checked_abs().ok_or(Error::Overflow)?;
    let diameter = radius.checked_mul(2).ok_or(Error::Overflow)?;
    Ok(magnitude <= diameter)
}

fn reference_disposition(shift: i64, radius: i64) -> Exact<ReferenceDisposition> {
    if reference_families_overlap(shift, radius)? {
        Ok(ReferenceDisposition::OverlapOrUnresolved)
    } else {
        Ok(ReferenceDisposition::Separates)
    }
}

/// Same observed sensor path can admit different fault-count explanations:
/// (latent x, offsets [+d,+d,0]) and
/// (latent x+d, offsets [0,0,-d]).
fn two_fault_vs_one_fault_worlds(
    latent: i64,
    shift: i64,
    gains: &[i64],
) -> Exact<(Vec<Vec<i64>>, Vec<Vec<i64>>)> {
    if gains.len() != 3 {
        return Err(Error::LengthMismatch);
    }
    let world_two_faults = observations(
        &[latent],
        gains,
        &[shift, shift, 0],
    )?;
    let shifted_latent = latent.checked_add(shift).ok_or(Error::Overflow)?;
    let world_one_fault = observations(
        &[shifted_latent],
        gains,
        &[0, 0, shift.checked_neg().ok_or(Error::Overflow)?],
    )?;
    Ok((world_two_faults, world_one_fault))
}

fn main() {
    let latent = [100_i64, 110, 90, 105];
    let shift = 5_i64;
    let gains = [2_i64, 3, 5];

    match (
        physical_shift_world(&latent, shift, &gains),
        common_sensor_mode_world(&latent, shift, &gains),
        reference_disposition(shift, 1),
        reference_disposition(shift, 3),
        two_fault_vs_one_fault_worlds(100, shift, &gains),
    ) {
        (Ok(process), Ok(sensor_mode), Ok(narrow_reference), Ok(wide_reference), Ok((two, one))) => {
            println!("sensor_only_process_equals_common_mode={}", process == sensor_mode);
            println!("narrow_reference={narrow_reference}");
            println!("wide_reference={wide_reference}");
            println!("two_fault_equals_one_fault_observations={}", two == one);
            println!("process_sensor_path={process:?}");
            println!("multi_fault_ambiguous_path={two:?}");
        }
        result => {
            eprintln!("SDCB equivalence fixture failed closed: {result:?}");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LATENT: [i64; 4] = [100, 110, 90, 105];
    const GAINS: [i64; 3] = [2, 3, 5];
    const SHIFT: i64 = 5;

    #[test]
    fn physical_shift_and_common_sensor_mode_have_identical_sensor_paths() {
        let process = physical_shift_world(&LATENT, SHIFT, &GAINS).unwrap();
        let common_sensor = common_sensor_mode_world(&LATENT, SHIFT, &GAINS).unwrap();
        assert_eq!(process, common_sensor);
        assert_eq!(
            process,
            vec![
                vec![210, 315, 525],
                vec![230, 345, 575],
                vec![190, 285, 475],
                vec![220, 330, 550],
            ]
        );
    }

    #[test]
    fn persistent_independent_reference_breaks_equivalence_when_tight_enough() {
        assert_eq!(
            reference_disposition(SHIFT, 1).unwrap(),
            ReferenceDisposition::Separates
        );
        assert_eq!(
            reference_disposition(SHIFT, 3).unwrap(),
            ReferenceDisposition::OverlapOrUnresolved
        );
    }

    #[test]
    fn two_sensor_faults_and_one_sensor_fault_can_have_identical_paths() {
        let (two_faults, one_fault) =
            two_fault_vs_one_fault_worlds(100, SHIFT, &GAINS).unwrap();
        assert_eq!(two_faults, one_fault);
        assert_eq!(two_faults, vec![vec![210, 315, 500]]);
    }

    #[test]
    fn isolated_channel_fault_is_not_the_common_mode_control() {
        let process = physical_shift_world(&[100, 100], SHIFT, &GAINS).unwrap();
        let isolated_fault =
            observations(&[100, 100], &GAINS, &[0, SHIFT, 0]).unwrap();
        assert_ne!(process, isolated_fault);
        assert_eq!(isolated_fault, vec![vec![200, 315, 500], vec![200, 315, 500]]);
    }

    #[test]
    fn reference_overlap_boundary_is_inclusive() {
        assert!(reference_families_overlap(6, 3).unwrap());
        assert!(reference_families_overlap(-6, 3).unwrap());
        assert!(!reference_families_overlap(7, 3).unwrap());
        assert!(!reference_families_overlap(-7, 3).unwrap());
        assert!(reference_families_overlap(0, 0).unwrap());
    }

    #[test]
    fn invalid_shapes_and_gains_fail_closed() {
        assert_eq!(
            observations(&[], &GAINS, &[0, 0, 0]),
            Err(Error::EmptyTrajectory)
        );
        assert_eq!(observations(&[1], &[], &[]), Err(Error::EmptyChannels));
        assert_eq!(
            observations(&[1], &GAINS, &[0, 0]),
            Err(Error::LengthMismatch)
        );
        assert_eq!(
            observations(&[1], &[1, 0], &[0, 0]),
            Err(Error::NonPositiveGain)
        );
        assert_eq!(
            two_fault_vs_one_fault_worlds(1, 1, &[1, 2]),
            Err(Error::LengthMismatch)
        );
        assert_eq!(
            reference_families_overlap(1, -1),
            Err(Error::NegativeReferenceOffsetRadius)
        );
    }

    #[test]
    fn integer_overflow_never_becomes_a_valid_observation() {
        assert_eq!(
            observations(&[i64::MAX], &[2], &[0]),
            Err(Error::Overflow)
        );
        assert_eq!(
            physical_shift_world(&[i64::MAX], 1, &[1]),
            Err(Error::Overflow)
        );
        assert_eq!(
            reference_families_overlap(i64::MIN, 1),
            Err(Error::Overflow)
        );
    }
}