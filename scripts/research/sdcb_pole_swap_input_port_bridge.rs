//! SDCB bridge: distinguish process dynamics from instrument response.
//!
//! This file composes with the Active Science v2 reference rather than
//! introducing another selector or policy oracle. The same candidate-visible
//! API is evaluated under two explicitly separated input ports:
//!   1. upstream_measurand: the command passes through process dynamics;
//!   2. sensor_inlet_calibration: the test stimulus bypasses process dynamics.
//!
//! The pair below has an exactly identical upstream transfer function after
//! swapping the physical and sensor poles, but the sensor-inlet step resolves
//! the sensor pole. All rates and gains are dyadic rationals, so the frozen
//! trace controls are exactly representable in binary floating point.

#![allow(dead_code)]

#[path = "sdcb_active_science_v2.rs"]
mod active;

use active::{
    CandidateEpisode, EvaluatorSecret, LinearHypothesis, Matrix, Probe, ResourceVector,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InjectionPort {
    UpstreamMeasurand,
    SensorInletCalibration,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PortEpisode {
    pub injection_port: InjectionPort,
    pub episode: CandidateEpisode,
}

fn resource(query_units: u32, experiment_units: u32, measurement_units: u32) -> ResourceVector {
    ResourceVector {
        query_units,
        experiment_units,
        measurement_units,
    }
}

pub fn pole_swap_port_episode(port: InjectionPort) -> PortEpisode {
    let a_fast_upstream =
        Matrix::new(vec![vec![0.5, 0.0], vec![0.75, 0.25]]).expect("fixed matrix is valid");
    let a_slow_upstream =
        Matrix::new(vec![vec![0.25, 0.0], vec![0.5, 0.5]]).expect("fixed matrix is valid");
    // The inlet port disconnects the unknown process output from the sensor.
    // The process state still evolves, but it cannot drive the measured state.
    let a_fast_sensor_inlet =
        Matrix::new(vec![vec![0.5, 0.0], vec![0.0, 0.25]]).expect("fixed matrix is valid");
    let a_slow_sensor_inlet =
        Matrix::new(vec![vec![0.25, 0.0], vec![0.0, 0.5]]).expect("fixed matrix is valid");
    let output_sensor =
        Matrix::new(vec![vec![0.0, 1.0]]).expect("fixed output sensor is valid");

    let (a_fast_process, a_slow_process, b_fast_process, b_slow_process, episode_id, probe_id) =
        match port {
            InjectionPort::UpstreamMeasurand => (
                a_fast_upstream,
                a_slow_upstream,
                vec![0.5, 0.0],
                vec![0.75, 0.0],
                "pole-swap-upstream-v1",
                "upstream-test-pulse",
            ),
            InjectionPort::SensorInletCalibration => (
                a_fast_sensor_inlet,
                a_slow_sensor_inlet,
                vec![0.0, 0.75],
                vec![0.0, 0.5],
                "pole-swap-sensor-inlet-v1",
                "sensor-inlet-step",
            ),
        };

    let hypotheses = vec![
        LinearHypothesis {
            hypothesis_id: "physical-fast-sensor-slow".into(),
            a: a_fast_process,
            b: b_fast_process,
            c: output_sensor.clone(),
        },
        LinearHypothesis {
            hypothesis_id: "physical-slow-sensor-fast".into(),
            a: a_slow_process,
            b: b_slow_process,
            c: output_sensor,
        },
    ];

    let episode = CandidateEpisode {
        schema_version: "sdcb-active-science-v2".into(),
        episode_id: episode_id.into(),
        hypotheses,
        initial_state: vec![0.0, 0.0],
        passive_sensor_index: 0,
        passive_input_sequence: vec![0.0, 0.0, 0.0],
        passive_observation_trace: vec![0.0, 0.0, 0.0, 0.0],
        sensor_noise_bound: 1.0 / 64.0,
        maximum_absolute_input: 1.0,
        permitted_probes: vec![
            Probe {
                probe_id: "zero-control".into(),
                sensor_index: 0,
                input_sequence: vec![0.0, 0.0, 0.0],
                cost: resource(1, 0, 1),
            },
            Probe {
                probe_id: probe_id.into(),
                sensor_index: 0,
                input_sequence: vec![1.0, 0.0, 0.0],
                cost: resource(1, 1, 1),
            },
        ],
        remaining_budget: resource(2, 1, 2),
    };

    active::validate_episode(&episode).expect("frozen pole-swap episode must validate");
    PortEpisode {
        injection_port: port,
        episode,
    }
}

fn probe<'a>(episode: &'a CandidateEpisode, probe_id: &str) -> &'a Probe {
    episode
        .permitted_probes
        .iter()
        .find(|candidate| candidate.probe_id == probe_id)
        .expect("frozen probe must exist")
}

#[cfg(test)]
mod tests {
    use super::*;
    use active::{candidate_set_disposition, CandidateSetDisposition};

    const TRUE_WORLDS: [&str; 2] = [
        "physical-fast-sensor-slow",
        "physical-slow-sensor-fast",
    ];

    #[test]
    fn upstream_response_is_invariant_under_pole_swap_for_128_sequences() {
        let port = pole_swap_port_episode(InjectionPort::UpstreamMeasurand);
        let episode = &port.episode;

        for seed in 0..128usize {
            let inputs: Vec<f64> = (0..12)
                .map(|step| {
                    (((seed * 37 + step * 19 + step * step) % 17) as i32 - 8) as f64 / 8.0
                })
                .collect();

            let fast = active::predict_trace(
                &episode.hypotheses[0],
                &episode.initial_state,
                0,
                &inputs,
            )
            .unwrap();
            let swapped = active::predict_trace(
                &episode.hypotheses[1],
                &episode.initial_state,
                0,
                &inputs,
            )
            .unwrap();

            assert_eq!(fast, swapped, "upstream transfer mismatch at seed {seed}");
        }
    }

    #[test]
    fn upstream_challenge_is_non_identifying_despite_full_state_observability() {
        let port = pole_swap_port_episode(InjectionPort::UpstreamMeasurand);
        let episode = &port.episode;
        let upstream_probe = probe(episode, "upstream-test-pulse");

        assert_eq!(active::observability_rank(&episode.hypotheses[0], 0).unwrap(), 2);
        assert_eq!(active::observability_rank(&episode.hypotheses[1], 0).unwrap(), 2);
        assert_eq!(
            active::minimum_pairwise_margin(episode, upstream_probe).unwrap(),
            -1.0 / 32.0
        );
        assert_eq!(active::choose_discriminating_probe(episode).unwrap(), None);
    }

    #[test]
    fn upstream_receipts_never_claim_a_unique_pole_assignment() {
        let port = pole_swap_port_episode(InjectionPort::UpstreamMeasurand);
        let episode = &port.episode;
        let upstream_probe = probe(episode, "upstream-test-pulse");

        for true_world in TRUE_WORLDS {
            for seed in 0..64u64 {
                let receipt = active::execute_reference_probe(
                    episode,
                    &EvaluatorSecret {
                        true_hypothesis_id: true_world.into(),
                        noise_seed: seed,
                    },
                    "upstream-test-pulse",
                )
                .unwrap();

                let compatible =
                    active::consistent_hypotheses(episode, upstream_probe, &receipt).unwrap();
                assert_eq!(compatible.len(), 2);
                assert!(matches!(
                    candidate_set_disposition(&compatible),
                    CandidateSetDisposition::MultipleCandidates(_)
                ));
            }
        }
    }

    #[test]
    fn sensor_inlet_step_has_exact_separating_traces_and_margin() {
        let port = pole_swap_port_episode(InjectionPort::SensorInletCalibration);
        let episode = &port.episode;
        let inlet_probe = probe(episode, "sensor-inlet-step");

        let fast = active::predict_trace(
            &episode.hypotheses[0],
            &episode.initial_state,
            inlet_probe.sensor_index,
            &inlet_probe.input_sequence,
        )
        .unwrap();
        let slow = active::predict_trace(
            &episode.hypotheses[1],
            &episode.initial_state,
            inlet_probe.sensor_index,
            &inlet_probe.input_sequence,
        )
        .unwrap();

        assert_eq!(fast, vec![0.0, 0.75, 0.1875, 0.046875]);
        assert_eq!(slow, vec![0.0, 0.5, 0.25, 0.125]);
        // An arbitrary nonzero process state must not leak through the
        // calibration-port model; the sensor response depends only on d.
        let nonzero_process_fast = active::predict_trace(
            &episode.hypotheses[0],
            &[1.0, 0.0],
            inlet_probe.sensor_index,
            &inlet_probe.input_sequence,
        )
        .unwrap();
        let nonzero_process_slow = active::predict_trace(
            &episode.hypotheses[1],
            &[1.0, 0.0],
            inlet_probe.sensor_index,
            &inlet_probe.input_sequence,
        )
        .unwrap();
        assert_eq!(nonzero_process_fast, fast);
        assert_eq!(nonzero_process_slow, slow);
        assert_eq!(active::observability_rank(&episode.hypotheses[0], 0).unwrap(), 1);
        assert_eq!(active::observability_rank(&episode.hypotheses[1], 0).unwrap(), 1);
        assert_eq!(
            active::minimum_pairwise_margin(episode, inlet_probe).unwrap(),
            7.0 / 32.0
        );
        assert_eq!(
            active::choose_discriminating_probe(episode)
                .unwrap()
                .unwrap()
                .probe_id,
            "sensor-inlet-step"
        );
    }

    #[test]
    fn sensor_inlet_receipts_identify_the_true_assignment_across_128_seeds() {
        let port = pole_swap_port_episode(InjectionPort::SensorInletCalibration);
        let episode = &port.episode;
        let inlet_probe = probe(episode, "sensor-inlet-step");

        for true_world in TRUE_WORLDS {
            for seed in 0..128u64 {
                let receipt = active::execute_reference_probe(
                    episode,
                    &EvaluatorSecret {
                        true_hypothesis_id: true_world.into(),
                        noise_seed: seed,
                    },
                    "sensor-inlet-step",
                )
                .unwrap();

                let compatible =
                    active::consistent_hypotheses(episode, inlet_probe, &receipt).unwrap();
                assert_eq!(compatible, vec![true_world]);
                assert_eq!(
                    candidate_set_disposition(&compatible),
                    CandidateSetDisposition::UniqueCandidate(true_world.into())
                );
            }
        }
    }

    #[test]
    fn no_measurement_budget_forces_abstention_and_rejects_execution() {
        for port in [
            InjectionPort::UpstreamMeasurand,
            InjectionPort::SensorInletCalibration,
        ] {
            let mut episode = pole_swap_port_episode(port).episode;
            episode.remaining_budget.measurement_units = 0;

            assert_eq!(active::choose_discriminating_probe(&episode).unwrap(), None);
            assert_eq!(
                active::execute_reference_probe(
                    &episode,
                    &EvaluatorSecret {
                        true_hypothesis_id: TRUE_WORLDS[0].into(),
                        noise_seed: 1,
                    },
                    match port {
                        InjectionPort::UpstreamMeasurand => "upstream-test-pulse",
                        InjectionPort::SensorInletCalibration => "sensor-inlet-step",
                    },
                ),
                Err(active::ActiveScienceError::BudgetExceeded)
            );
        }
    }

    #[test]
    fn receipt_cannot_be_rebound_between_upstream_and_sensor_inlet_campaigns() {
        let upstream = pole_swap_port_episode(InjectionPort::UpstreamMeasurand);
        let inlet = pole_swap_port_episode(InjectionPort::SensorInletCalibration);
        let inlet_receipt = active::execute_reference_probe(
            &inlet.episode,
            &EvaluatorSecret {
                true_hypothesis_id: TRUE_WORLDS[0].into(),
                noise_seed: 9,
            },
            "sensor-inlet-step",
        )
        .unwrap();

        assert_eq!(
            active::consistent_hypotheses(
                &upstream.episode,
                probe(&upstream.episode, "upstream-test-pulse"),
                &inlet_receipt,
            ),
            Err(active::ActiveScienceError::InvalidReceipt)
        );
    }

    #[test]
    fn zero_control_never_masquerades_as_a_discriminating_probe() {
        for port in [
            InjectionPort::UpstreamMeasurand,
            InjectionPort::SensorInletCalibration,
        ] {
            let episode = pole_swap_port_episode(port).episode;
            let no_op = probe(&episode, "zero-control");
            assert_eq!(
                active::minimum_pairwise_margin(&episode, no_op).unwrap(),
                -1.0 / 32.0
            );
        }
    }
}
