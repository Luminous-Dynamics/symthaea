//! SDCB multi-pole permutation-orbit benchmark.
//!
//! The complete upstream cascade transfer function is invariant to every
//! permutation of its first-order poles. A sensor-inlet calibration port
//! disconnects the process states and identifies the instrument pole, while
//! leaving the ordering of the process poles unresolved.
//!
//! This is a benchmark/reference adapter. It reuses the Active Science v2
//! validation, trace, receipt, and candidate-set functions; it adds no planner.

#![allow(dead_code)]

#[path = "sdcb_active_science_v2.rs"]
mod active;

use active::{
    CandidateEpisode, EvaluatorSecret, LinearHypothesis, Matrix, ObservationReceipt, Probe,
    ResourceVector,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InjectionPort {
    UpstreamMeasurand,
    SensorInletCalibration,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DyadicPole {
    pub numerator: u32,
    pub denominator: u32,
}

impl DyadicPole {
    pub fn canonical(self) -> Self {
        let divisor = gcd(self.numerator, self.denominator);
        Self {
            numerator: self.numerator / divisor,
            denominator: self.denominator / divisor,
        }
    }

    pub fn value(self) -> f64 {
        self.numerator as f64 / self.denominator as f64
    }

    pub fn label(self) -> String {
        let p = self.canonical();
        format!("{}/{}", p.numerator, p.denominator)
    }
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let remainder = a % b;
        a = b;
        b = remainder;
    }
    a.max(1)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PoleAssignment {
    pub hypothesis_id: String,
    /// Ordered process-stage poles. The instrument pole is stored separately.
    pub process_poles: Vec<DyadicPole>,
    pub sensor_pole: DyadicPole,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PolePermutationChallenge {
    pub injection_port: InjectionPort,
    pub episode: CandidateEpisode,
    pub assignments: Vec<PoleAssignment>,
}

fn factorial(n: usize) -> usize {
    (1..=n).product()
}

fn all_permutations(values: &[DyadicPole]) -> Vec<Vec<DyadicPole>> {
    fn visit(
        values: &[DyadicPole],
        used: &mut [bool],
        current: &mut Vec<DyadicPole>,
        output: &mut Vec<Vec<DyadicPole>>,
    ) {
        if current.len() == values.len() {
            output.push(current.clone());
            return;
        }
        for index in 0..values.len() {
            if used[index] {
                continue;
            }
            used[index] = true;
            current.push(values[index]);
            visit(values, used, current, output);
            current.pop();
            used[index] = false;
        }
    }

    let mut output = Vec::with_capacity(factorial(values.len()));
    visit(
        values,
        &mut vec![false; values.len()],
        &mut Vec::with_capacity(values.len()),
        &mut output,
    );
    output
}

fn resource(query: u32, experiment: u32, measurement: u32) -> ResourceVector {
    ResourceVector {
        query_units: query,
        experiment_units: experiment,
        measurement_units: measurement,
    }
}

fn same_pole(a: DyadicPole, b: DyadicPole) -> bool {
    a.canonical() == b.canonical()
}

/// Generate every assignment of n distinct poles to n cascade stages,
/// where the final stage is the instrument response.
///
/// Upstream A is lower-bidiagonal and B enters the first state. The cascade
/// transfer is the product of the n scalar first-order transfers, hence
/// invariant to pole order. Inlet A is diagonal and B enters only the final
/// sensor state, so autonomous process states cannot leak into calibration.
pub fn pole_permutation_challenge(
    poles: &[DyadicPole],
    injection_port: InjectionPort,
    sensor_noise_bound: f64,
) -> Result<PolePermutationChallenge, active::ActiveScienceError> {
    let n = poles.len();
    if !(2..=4).contains(&n) || !sensor_noise_bound.is_finite() || sensor_noise_bound < 0.0 {
        return Err(active::ActiveScienceError::InvalidEpisode);
    }

    let mut canonical: Vec<DyadicPole> = poles.iter().map(|p| p.canonical()).collect();
    for pole in &canonical {
        if pole.denominator == 0 || pole.numerator == 0 || pole.numerator >= pole.denominator {
            return Err(active::ActiveScienceError::InvalidEpisode);
        }
    }
    canonical.sort_by(|a, b| a.value().total_cmp(&b.value()));
    for i in 0..canonical.len() {
        if canonical[..i].iter().any(|p| same_pole(*p, canonical[i])) {
            return Err(active::ActiveScienceError::DuplicateIdentifier);
        }
    }

    let permutations = all_permutations(&canonical);
    let mut hypotheses = Vec::with_capacity(permutations.len());
    let mut assignments = Vec::with_capacity(permutations.len());

    for (index, ordering) in permutations.iter().enumerate() {
        let hypothesis_id = format!("pole-permutation-n{}-{:02}", n, index + 1);
        let retentions: Vec<f64> = ordering.iter().map(|p| p.value()).collect();
        let mut a = vec![vec![0.0; n]; n];
        let mut b = vec![0.0; n];
        let mut c = vec![0.0; n];
        c[n - 1] = 1.0;

        for stage in 0..n {
            a[stage][stage] = retentions[stage];
            match injection_port {
                InjectionPort::UpstreamMeasurand => {
                    if stage > 0 {
                        a[stage][stage - 1] = 1.0 - retentions[stage];
                    }
                    if stage == 0 {
                        b[stage] = 1.0 - retentions[stage];
                    }
                }
                InjectionPort::SensorInletCalibration => {
                    // Deliberately no process-to-sensor coupling.
                    if stage == n - 1 {
                        b[stage] = 1.0 - retentions[stage];
                    }
                }
            }
        }

        hypotheses.push(LinearHypothesis {
            hypothesis_id: hypothesis_id.clone(),
            a: Matrix::new(a)?,
            b,
            c: Matrix::new(vec![c])?,
        });

        assignments.push(PoleAssignment {
            hypothesis_id,
            process_poles: ordering[..n - 1].to_vec(),
            sensor_pole: ordering[n - 1],
        });
    }

    let port_name = match injection_port {
        InjectionPort::UpstreamMeasurand => "upstream",
        InjectionPort::SensorInletCalibration => "sensor-inlet",
    };
    let probe_id = match injection_port {
        InjectionPort::UpstreamMeasurand => "upstream-permutation-pulse",
        InjectionPort::SensorInletCalibration => "sensor-inlet-permutation-step",
    };
    let mut probe_inputs = vec![0.0; n];
    probe_inputs[0] = 1.0;

    let episode = CandidateEpisode {
        schema_version: "sdcb-active-science-v2".into(),
        episode_id: format!("pole-permutation-{n}-{port_name}-v1"),
        hypotheses,
        initial_state: vec![0.0; n],
        passive_sensor_index: 0,
        passive_input_sequence: vec![0.0; n],
        passive_observation_trace: vec![0.0; n + 1],
        sensor_noise_bound,
        maximum_absolute_input: 1.0,
        permitted_probes: vec![
            Probe {
                probe_id: "zero-control".into(),
                sensor_index: 0,
                input_sequence: vec![0.0; n],
                cost: resource(1, 0, 1),
            },
            Probe {
                probe_id: probe_id.into(),
                sensor_index: 0,
                input_sequence: probe_inputs,
                cost: resource(1, 1, 1),
            },
        ],
        remaining_budget: resource(2, 1, 2),
    };

    active::validate_episode(&episode)?;
    Ok(PolePermutationChallenge {
        injection_port,
        episode,
        assignments,
    })
}

pub fn sensor_poles_for_candidates(
    compatible_ids: &[String],
    assignments: &[PoleAssignment],
) -> Result<Vec<DyadicPole>, active::ActiveScienceError> {
    let mut poles = Vec::new();
    for id in compatible_ids {
        let assignment = assignments
            .iter()
            .find(|assignment| assignment.hypothesis_id == *id)
            .ok_or(active::ActiveScienceError::InvalidReceipt)?;
        let sensor_pole = assignment.sensor_pole.canonical();
        if !poles.iter().any(|pole| same_pole(*pole, sensor_pole)) {
            poles.push(sensor_pole);
        }
    }
    poles.sort_by(|a: &DyadicPole, b| a.value().total_cmp(&b.value()));
    Ok(poles)
}

/// Worst-case target-projection margin for identifying the sensor pole.
/// This is a diagnostic for the declared candidate family, not a policy.
pub fn sensor_pole_margin(challenge: &PolePermutationChallenge) -> Option<f64> {
    let mut unique: Vec<DyadicPole> = Vec::new();
    for assignment in &challenge.assignments {
        let pole = assignment.sensor_pole.canonical();
        if !unique.iter().any(|existing| same_pole(*existing, pole)) {
            unique.push(pole);
        }
    }
    if unique.len() < 2 {
        return None;
    }
    let mut minimum_gap = f64::INFINITY;
    for i in 0..unique.len() {
        for j in (i + 1)..unique.len() {
            minimum_gap = minimum_gap.min((unique[i].value() - unique[j].value()).abs());
        }
    }
    Some(minimum_gap - 2.0 * challenge.episode.sensor_noise_bound)
}

fn challenge_probe<'a>(episode: &'a CandidateEpisode, port: InjectionPort) -> &'a Probe {
    let id = match port {
        InjectionPort::UpstreamMeasurand => "upstream-permutation-pulse",
        InjectionPort::SensorInletCalibration => "sensor-inlet-permutation-step",
    };
    episode
        .permitted_probes
        .iter()
        .find(|probe| probe.probe_id == id)
        .expect("generated challenge includes its port-specific probe")
}

#[cfg(test)]
mod tests {
    use super::*;
    use active::{CandidateSetDisposition, candidate_set_disposition};

    const NOISE: f64 = 1.0 / 256.0;
    const FOUR_POLES: [DyadicPole; 4] = [
        DyadicPole {
            numerator: 1,
            denominator: 2,
        },
        DyadicPole {
            numerator: 1,
            denominator: 4,
        },
        DyadicPole {
            numerator: 1,
            denominator: 8,
        },
        DyadicPole {
            numerator: 1,
            denominator: 16,
        },
    ];

    fn expected_factorial(n: usize) -> usize {
        factorial(n)
    }

    fn pole_for_id<'a>(assignments: &'a [PoleAssignment], id: &str) -> &'a PoleAssignment {
        assignments
            .iter()
            .find(|assignment| assignment.hypothesis_id == id)
            .unwrap()
    }

    #[test]
    fn upstream_transfer_is_permutation_invariant_for_two_three_and_four_poles() {
        for n in 2..=4 {
            let challenge = pole_permutation_challenge(
                &FOUR_POLES[..n],
                InjectionPort::UpstreamMeasurand,
                NOISE,
            )
            .unwrap();
            assert_eq!(challenge.episode.hypotheses.len(), expected_factorial(n));
            assert_eq!(challenge.assignments.len(), expected_factorial(n));

            for hypothesis in &challenge.episode.hypotheses {
                assert_eq!(active::observability_rank(hypothesis, 0).unwrap(), n);
            }

            for seed in 0..128usize {
                let inputs: Vec<f64> = (0..16)
                    .map(|step| {
                        (((seed * 37 + step * 19 + step * step) % 17) as i32 - 8) as f64 / 8.0
                    })
                    .collect();
                let reference = active::predict_trace(
                    &challenge.episode.hypotheses[0],
                    &challenge.episode.initial_state,
                    0,
                    &inputs,
                )
                .unwrap();
                for hypothesis in &challenge.episode.hypotheses[1..] {
                    let candidate = active::predict_trace(
                        hypothesis,
                        &challenge.episode.initial_state,
                        0,
                        &inputs,
                    )
                    .unwrap();
                    assert_eq!(reference.len(), candidate.len());
                    for (time, (expected, actual)) in reference.iter().zip(&candidate).enumerate() {
                        assert!(
                            (expected - actual).abs() <= 1.0e-12,
                            "n={n}, seed={seed}, time={time}: {expected} != {actual}"
                        );
                    }
                }
            }

            let pulse = challenge_probe(&challenge.episode, InjectionPort::UpstreamMeasurand);
            assert!(active::minimum_pairwise_margin(&challenge.episode, pulse).unwrap() <= 0.0);
            assert_eq!(
                active::choose_discriminating_probe(&challenge.episode).unwrap(),
                None
            );
        }
    }

    #[test]
    fn inlet_calibration_identifies_sensor_pole_but_not_process_order() {
        for n in 2..=4 {
            let challenge = pole_permutation_challenge(
                &FOUR_POLES[..n],
                InjectionPort::SensorInletCalibration,
                NOISE,
            )
            .unwrap();
            assert_eq!(challenge.episode.hypotheses.len(), expected_factorial(n));
            assert_eq!(
                active::observability_rank(&challenge.episode.hypotheses[0], 0).unwrap(),
                1
            );

            let expected_remaining = factorial(n - 1);
            let inlet = challenge_probe(&challenge.episode, InjectionPort::SensorInletCalibration);
            assert!(sensor_pole_margin(&challenge).unwrap() > 0.0);

            // A nonzero process-only initial state must not leak through the
            // block-diagonal sensor-inlet calibration port.
            let process_initial: Vec<f64> = (0..n)
                .map(|index| if index == 0 { 1.0 } else { 0.0 })
                .collect();
            let process_only_trace = active::predict_trace(
                &challenge.episode.hypotheses[0],
                &process_initial,
                0,
                &inlet.input_sequence,
            )
            .unwrap();
            let zero_initial_trace = active::predict_trace(
                &challenge.episode.hypotheses[0],
                &challenge.episode.initial_state,
                0,
                &inlet.input_sequence,
            )
            .unwrap();
            assert_eq!(process_only_trace, zero_initial_trace);

            for assignment in &challenge.assignments {
                for seed in 0..16u64 {
                    let receipt = active::execute_reference_probe(
                        &challenge.episode,
                        &EvaluatorSecret {
                            true_hypothesis_id: assignment.hypothesis_id.clone(),
                            noise_seed: seed,
                        },
                        &inlet.probe_id,
                    )
                    .unwrap();
                    let compatible =
                        active::consistent_hypotheses(&challenge.episode, inlet, &receipt).unwrap();
                    assert_eq!(compatible.len(), expected_remaining);
                    let projected =
                        sensor_poles_for_candidates(&compatible, &challenge.assignments).unwrap();
                    assert_eq!(projected, vec![assignment.sensor_pole.canonical()]);
                }
            }

            if n == 2 {
                assert!(
                    active::choose_discriminating_probe(&challenge.episode)
                        .unwrap()
                        .is_some()
                );
            } else {
                // A whole-model selector must still abstain: process-stage
                // permutations remain observationally equivalent at the inlet.
                assert_eq!(
                    active::choose_discriminating_probe(&challenge.episode).unwrap(),
                    None
                );
            }
        }
    }

    #[test]
    fn target_projection_does_not_claim_a_unique_full_mechanism() {
        let challenge =
            pole_permutation_challenge(&FOUR_POLES, InjectionPort::SensorInletCalibration, NOISE)
                .unwrap();
        let inlet = challenge_probe(&challenge.episode, InjectionPort::SensorInletCalibration);
        let first = &challenge.assignments[0];
        let receipt = active::execute_reference_probe(
            &challenge.episode,
            &EvaluatorSecret {
                true_hypothesis_id: first.hypothesis_id.clone(),
                noise_seed: 17,
            },
            &inlet.probe_id,
        )
        .unwrap();
        let compatible =
            active::consistent_hypotheses(&challenge.episode, inlet, &receipt).unwrap();
        assert_eq!(compatible.len(), 6);
        assert!(matches!(
            candidate_set_disposition(&compatible),
            CandidateSetDisposition::MultipleCandidates(_)
        ));
        assert_eq!(
            sensor_poles_for_candidates(&compatible, &challenge.assignments).unwrap(),
            vec![first.sensor_pole]
        );
    }

    #[test]
    fn near_coincident_sensor_poles_remain_unresolved_at_declared_noise() {
        let close_poles = [
            DyadicPole {
                numerator: 1,
                denominator: 2,
            },
            DyadicPole {
                numerator: 255,
                denominator: 512,
            },
        ];
        let challenge =
            pole_permutation_challenge(&close_poles, InjectionPort::SensorInletCalibration, NOISE)
                .unwrap();
        assert!((sensor_pole_margin(&challenge).unwrap() - (-3.0 / 512.0)).abs() < 1.0e-12);

        let inlet = challenge_probe(&challenge.episode, InjectionPort::SensorInletCalibration);
        let first_assignment = &challenge.assignments[0];
        let first_hypothesis = challenge
            .episode
            .hypotheses
            .iter()
            .find(|h| h.hypothesis_id == first_assignment.hypothesis_id)
            .unwrap();
        let second_assignment = &challenge.assignments[1];
        let second_hypothesis = challenge
            .episode
            .hypotheses
            .iter()
            .find(|h| h.hypothesis_id == second_assignment.hypothesis_id)
            .unwrap();
        let trace_a = active::predict_trace(
            first_hypothesis,
            &challenge.episode.initial_state,
            0,
            &inlet.input_sequence,
        )
        .unwrap();
        let trace_b = active::predict_trace(
            second_hypothesis,
            &challenge.episode.initial_state,
            0,
            &inlet.input_sequence,
        )
        .unwrap();
        let midpoint: Vec<f64> = trace_a
            .iter()
            .zip(&trace_b)
            .map(|(a, b)| (a + b) / 2.0)
            .collect();
        let receipt = ObservationReceipt {
            episode_id: challenge.episode.episode_id.clone(),
            probe_id: inlet.probe_id.clone(),
            sensor_index: inlet.sensor_index,
            observed_trace: midpoint,
            declared_noise_bound: challenge.episode.sensor_noise_bound,
        };
        let compatible =
            active::consistent_hypotheses(&challenge.episode, inlet, &receipt).unwrap();
        assert_eq!(compatible.len(), 2);
        assert_eq!(
            sensor_poles_for_candidates(&compatible, &challenge.assignments)
                .unwrap()
                .len(),
            2
        );
        assert!(matches!(
            candidate_set_disposition(&compatible),
            CandidateSetDisposition::MultipleCandidates(_)
        ));
    }

    #[test]
    fn rejects_repeated_poles_and_invalid_dimensions() {
        let repeated = [
            DyadicPole {
                numerator: 1,
                denominator: 2,
            },
            DyadicPole {
                numerator: 2,
                denominator: 4,
            },
        ];
        assert_eq!(
            pole_permutation_challenge(&repeated, InjectionPort::UpstreamMeasurand, NOISE,),
            Err(active::ActiveScienceError::DuplicateIdentifier)
        );
        assert_eq!(
            pole_permutation_challenge(&[FOUR_POLES[0]], InjectionPort::UpstreamMeasurand, NOISE,),
            Err(active::ActiveScienceError::InvalidEpisode)
        );
    }

    #[test]
    fn zero_margin_boundary_does_not_promote_a_unique_sensor_pole() {
        let boundary_poles = [
            DyadicPole {
                numerator: 1,
                denominator: 2,
            },
            DyadicPole {
                numerator: 63,
                denominator: 128,
            },
        ];
        let challenge = pole_permutation_challenge(
            &boundary_poles,
            InjectionPort::SensorInletCalibration,
            NOISE,
        )
        .unwrap();
        assert!(sensor_pole_margin(&challenge).unwrap().abs() < 1.0e-12);

        let inlet = challenge_probe(&challenge.episode, InjectionPort::SensorInletCalibration);
        let first = active::predict_trace(
            &challenge.episode.hypotheses[0],
            &challenge.episode.initial_state,
            0,
            &inlet.input_sequence,
        )
        .unwrap();
        let second = active::predict_trace(
            &challenge.episode.hypotheses[1],
            &challenge.episode.initial_state,
            0,
            &inlet.input_sequence,
        )
        .unwrap();
        let midpoint: Vec<f64> = first
            .iter()
            .zip(&second)
            .map(|(a, b)| (a + b) / 2.0)
            .collect();
        let receipt = ObservationReceipt {
            episode_id: challenge.episode.episode_id.clone(),
            probe_id: inlet.probe_id.clone(),
            sensor_index: inlet.sensor_index,
            observed_trace: midpoint,
            declared_noise_bound: challenge.episode.sensor_noise_bound,
        };
        let compatible =
            active::consistent_hypotheses(&challenge.episode, inlet, &receipt).unwrap();
        assert_eq!(compatible.len(), 2);
        assert_eq!(
            sensor_poles_for_candidates(&compatible, &challenge.assignments)
                .unwrap()
                .len(),
            2
        );
    }
}
