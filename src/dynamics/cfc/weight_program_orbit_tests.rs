// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root

//! Metamorphic qualification for WSP edits over the complete S4 hidden-unit orbit.
//!
//! This is a candidate-only test: every program is materialized on a clone.
//! It distinguishes a correctly transported edit from raw-coordinate reuse,
//! canonicalize-then-edit, no-edit, and seeded random matched-sparsity controls.

use super::*;
use ndarray::Array1;
use std::collections::HashSet;
use symthaea_core::genesis::GenesisSeed;
use symthaea_core::weight_space_program::{
    CfCWeightGroupId, WeightModelSnapshot, WeightProgram, WeightProgramOperation,
    WeightProgramTarget,
};

const HIDDEN: usize = 4;

fn digest(byte: char) -> String {
    std::iter::repeat_n(byte, 64).collect()
}

fn group_values(snapshot: &WeightModelSnapshot, id: CfCWeightGroupId) -> Vec<f32> {
    snapshot
        .groups
        .iter()
        .find(|group| group.target == WeightProgramTarget::CfC(id.clone()))
        .expect("declared CfC parameter group")
        .values
        .clone()
}

fn permute_rows(values: &[f32], rows: usize, columns: usize, permutation: &[usize]) -> Vec<f32> {
    let mut result = vec![0.0; values.len()];
    for new_row in 0..rows {
        let old_row = permutation[new_row];
        for column in 0..columns {
            result[new_row * columns + column] = values[old_row * columns + column];
        }
    }
    result
}

fn permute_square(values: &[f32], dimension: usize, permutation: &[usize]) -> Vec<f32> {
    let mut result = vec![0.0; values.len()];
    for new_row in 0..dimension {
        for new_column in 0..dimension {
            result[new_row * dimension + new_column] =
                values[permutation[new_row] * dimension + permutation[new_column]];
        }
    }
    result
}

fn permute_columns(values: &[f32], rows: usize, columns: usize, permutation: &[usize]) -> Vec<f32> {
    let mut result = vec![0.0; values.len()];
    for row in 0..rows {
        for new_column in 0..columns {
            result[row * columns + new_column] = values[row * columns + permutation[new_column]];
        }
    }
    result
}

/// Convention: candidate[new_unit] = source[permutation[new_unit]].
fn make_permuted_network(source: &CfCNetwork, permutation: &[usize]) -> CfCNetwork {
    let task_digest = digest('d');
    let snapshot = cfc_weight_model_snapshot(source, task_digest).expect("source snapshot");
    let input = group_values(&snapshot, CfCWeightGroupId::CellInputProjection { cell: 0 });
    let recurrent = group_values(&snapshot, CfCWeightGroupId::CellRecurrentProjection { cell: 0 });
    let bias = group_values(&snapshot, CfCWeightGroupId::CellHiddenBias { cell: 0 });
    let tau = group_values(&snapshot, CfCWeightGroupId::CellTimeConstant { cell: 0 });
    let output = group_values(&snapshot, CfCWeightGroupId::OutputProjection);

    let replacements = vec![
        CfCParameterGroupReplacement {
            id: CfCParameterGroupId::CellInputProjection { cell: 0 },
            values: permute_rows(&input, HIDDEN, 2, permutation),
        },
        CfCParameterGroupReplacement {
            id: CfCParameterGroupId::CellRecurrentProjection { cell: 0 },
            values: permute_square(&recurrent, HIDDEN, permutation),
        },
        CfCParameterGroupReplacement {
            id: CfCParameterGroupId::CellHiddenBias { cell: 0 },
            values: permutation.iter().map(|index| bias[*index]).collect(),
        },
        CfCParameterGroupReplacement {
            id: CfCParameterGroupId::CellTimeConstant { cell: 0 },
            values: permutation.iter().map(|index| tau[*index]).collect(),
        },
        CfCParameterGroupReplacement {
            id: CfCParameterGroupId::OutputProjection,
            values: permute_columns(&output, 2, HIDDEN, permutation),
        },
    ];

    let mut candidate = source.clone();
    let base_digest = candidate.fingerprint().expect("permuted base fingerprint").model_digest;
    candidate
        .try_apply_parameter_group_replacements(&base_digest, &replacements)
        .expect("apply function-preserving hidden-unit permutation");
    candidate
}

fn one_coordinate_edit(
    snapshot: &WeightModelSnapshot,
    coordinate: usize,
    delta: f32,
    hypothesis: &str,
    evidence_receipt_id: &str,
) -> WeightProgram {
    WeightProgram {
        format_version: 1,
        architecture_digest: snapshot.architecture_digest.clone(),
        manifest_digest: snapshot.manifest_digest.clone(),
        base_model_digest: snapshot.model_digest.clone(),
        target_specification_digest: digest('d'),
        fault_hypothesis_ids: vec![hypothesis.to_owned()],
        evidence_receipt_ids: vec![evidence_receipt_id.to_owned()],
        max_changed_parameters: 1,
        max_total_l2_delta: 10.0,
        max_abs_delta: 10.0,
        operations: vec![WeightProgramOperation::AddDelta {
            target: WeightProgramTarget::CfC(CfCWeightGroupId::CellTimeConstant { cell: 0 }),
            offset: coordinate,
            values: vec![delta],
        }],
    }
}

/// Bind the frozen functional evidence to both model representations and the
/// exact permutation transport. Raw/random controls reuse this receipt so that
/// their only changed factor is the edited coordinate.
fn permutation_evidence_receipt_id(
    source_model_digest: &str,
    candidate_model_digest: &str,
    architecture_digest: &str,
    manifest_digest: &str,
    probe_digest: &str,
    permutation: &[usize],
) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"symthaea-wsp-s4-permutation-evidence-v1\0");
    for value in [
        source_model_digest,
        candidate_model_digest,
        architecture_digest,
        manifest_digest,
        probe_digest,
    ] {
        hasher.update(&(value.len() as u64).to_le_bytes());
        hasher.update(value.as_bytes());
    }
    hasher.update(&(permutation.len() as u64).to_le_bytes());
    for coordinate in permutation {
        hasher.update(&(*coordinate as u64).to_le_bytes());
    }
    format!("receipt:s4:{}", hasher.finalize().to_hex())
}

fn all_s4_permutations() -> Vec<Vec<usize>> {
    let mut permutations = Vec::with_capacity(24);
    for a in 0..HIDDEN {
        for b in 0..HIDDEN {
            if b == a { continue; }
            for c in 0..HIDDEN {
                if c == a || c == b { continue; }
                for d in 0..HIDDEN {
                    if d == a || d == b || d == c { continue; }
                    permutations.push(vec![a, b, c, d]);
                }
            }
        }
    }
    permutations
}

fn inverse_permutation(permutation: &[usize]) -> Vec<usize> {
    let mut inverse = vec![0; permutation.len()];
    for (new_index, old_index) in permutation.iter().copied().enumerate() {
        inverse[old_index] = new_index;
    }
    inverse
}

fn seeded_random_alternative(orbit_index: usize, mapped_index: usize) -> usize {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"symthaea-wsp-s4-orbit-random-control-v1\0");
    hasher.update(&(orbit_index as u64).to_le_bytes());
    hasher.update(&(mapped_index as u64).to_le_bytes());
    let bytes = hasher.finalize();
    let mut word = [0u8; 8];
    word.copy_from_slice(&bytes.as_bytes()[..8]);
    let offset = 1 + (u64::from_le_bytes(word) as usize % (HIDDEN - 1));
    (mapped_index + offset) % HIDDEN
}

fn inputs_and_dts() -> (Vec<Array1<f32>>, Vec<f32>) {
    (
        vec![
            Array1::from_vec(vec![0.25, -0.75]),
            Array1::from_vec(vec![-0.4, 0.6]),
            Array1::from_vec(vec![0.9, 0.1]),
            Array1::from_vec(vec![-0.2, -0.8]),
            Array1::from_vec(vec![0.71, -0.19]),
            Array1::from_vec(vec![-0.63, 0.42]),
        ],
        vec![0.05, 0.2, 0.1, 0.15, 0.12, 0.29],
    )
}

fn outputs(network: &CfCNetwork, inputs: &[Array1<f32>], dts: &[f32]) -> Vec<Vec<f32>> {
    let mut model = network.clone();
    model.reset();
    inputs.iter().zip(dts).map(|(input, dt)| model.forward(input, *dt).to_vec()).collect()
}

fn max_output_error(left: &[Vec<f32>], right: &[Vec<f32>]) -> f32 {
    left.iter()
        .zip(right)
        .flat_map(|(a, b)| a.iter().zip(b))
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
fn one_coordinate_wsp_edit_is_equivariant_over_the_complete_s4_hidden_unit_orbit() {
    let config = CfCNetworkConfig {
        input_dim: 2,
        hidden_dim: HIDDEN,
        num_layers: 1,
        output_dim: 2,
        cell_config: CfCConfig {
            input_dim: 2,
            hidden_dim: HIDDEN,
            use_backbone: false,
            dropout: 0.0,
            ..Default::default()
        },
        residual: false,
        bidirectional: false,
        enable_online_learning: false,
        ..Default::default()
    };
    let genesis = GenesisSeed::from_phrase("symthaea-wsp-s4-orbit-equivariance-v1");
    let source = CfCNetwork::from_genesis(config, &genesis, "wsp-s4-orbit-source");
    let task_digest = digest('d');
    let source_snapshot = cfc_weight_model_snapshot(&source, task_digest.clone()).expect("source snapshot");
    let tau = group_values(&source_snapshot, CfCWeightGroupId::CellTimeConstant { cell: 0 });
    let delta = tau[0] * 0.2;
    let (inputs, dts) = inputs_and_dts();
    let probes = inputs.iter().zip(&dts)
        .map(|(input, dt)| CfCFunctionalProbe { input: input.to_vec(), dt: *dt })
        .collect::<Vec<_>>();
    let source_signatures = cfc_hidden_unit_activation_signatures(&source, 0, &probes)
        .expect("source functional signatures");
    assert_eq!(source_signatures.model_digest, source_snapshot.model_digest);
    let identity_permutation = (0..HIDDEN).collect::<Vec<_>>();
    let source_evidence_receipt = permutation_evidence_receipt_id(
        &source_signatures.model_digest,
        &source_signatures.model_digest,
        &source_signatures.architecture_digest,
        &source_signatures.manifest_digest,
        &source_signatures.probe_digest,
        &identity_permutation,
    );
    let source_program = one_coordinate_edit(
        &source_snapshot, 0, delta, "wsp:tau-coordinate-intervention", &source_evidence_receipt);
    let source_candidate = materialize_cfc_weight_program(&source, task_digest.clone(), &source_program)
        .expect("source-coordinate candidate");
    let expected = outputs(&source_candidate.network, &inputs, &dts);
    let no_edit = outputs(&source, &inputs, &dts);
    let no_edit_distance = max_output_error(&expected, &no_edit);
    assert!(no_edit_distance > 1e-8,
        "the planted tau edit must have a measurable effect on the frozen probe sequence");
    let permutations = all_s4_permutations();
    assert_eq!(permutations.len(), 24, "all elements of S4 must be covered");

    let mut transported_successes = 0usize;
    let mut canonicalized_successes = 0usize;
    let mut identity_direct_successes = 0usize;
    let mut raw_coordinate_trials = 0usize;
    let mut raw_coordinate_mismatches = 0usize;
    let mut random_control_trials = 0usize;
    let mut random_control_mismatches = 0usize;
    let mut candidate_evidence_receipts = HashSet::new();

    for (orbit_index, permutation) in permutations.iter().enumerate() {
        let permuted = make_permuted_network(&source, permutation);
        let permuted_snapshot = cfc_weight_model_snapshot(&permuted, task_digest.clone())
            .expect("permuted model snapshot");
        assert_eq!(permuted_snapshot.architecture_digest, source_snapshot.architecture_digest);
        assert_eq!(permuted_snapshot.manifest_digest, source_snapshot.manifest_digest);
        let candidate_signatures = cfc_hidden_unit_activation_signatures(&permuted, 0, &probes)
            .expect("candidate functional signatures");
        assert_eq!(candidate_signatures.probe_digest, source_signatures.probe_digest);
        assert_eq!(candidate_signatures.model_digest, permuted_snapshot.model_digest);
        let permuted_base_outputs = outputs(&permuted, &inputs, &dts);
        let pre_edit_error = max_output_error(&no_edit, &permuted_base_outputs);
        assert!(pre_edit_error < 5e-6,
            "permutation itself must preserve the frozen source function; permutation={permutation:?}, error={pre_edit_error}");

        // The frozen probe evidence is rebound to the exact source/candidate pair
        // and the known coordinate transport. Every control below reuses it.
        let inverse = inverse_permutation(permutation);
        let mapped_coordinate = inverse[0];
        let identity = permutation.iter().enumerate().all(|(index, mapped)| index == *mapped);
        let candidate_evidence_receipt = permutation_evidence_receipt_id(
            &source_signatures.model_digest,
            &candidate_signatures.model_digest,
            &candidate_signatures.architecture_digest,
            &candidate_signatures.manifest_digest,
            &candidate_signatures.probe_digest,
            permutation,
        );
        assert!(candidate_evidence_receipts.insert(candidate_evidence_receipt.clone()),
            "each orbit element must produce a distinct pair-and-permutation-bound evidence receipt");
        if !identity {
            assert_ne!(candidate_evidence_receipt, source_evidence_receipt);
        }
        let transported_program = one_coordinate_edit(
            &permuted_snapshot, mapped_coordinate, delta, "wsp:tau-coordinate-intervention",
            &candidate_evidence_receipt);
        let transported = materialize_cfc_weight_program(&permuted, task_digest.clone(), &transported_program)
            .expect("transported-coordinate candidate");
        let transported_error = max_output_error(&expected, &outputs(&transported.network, &inputs, &dts));
        assert!(transported_error < 5e-6,
            "transported edit must commute with hidden-unit permutation; permutation={permutation:?}, error={transported_error}");
        transported_successes += 1;

        // Canonicalize then edit for every non-identity orbit element. The
        // identity element is already canonical, and the canonicalizer correctly
        // rejects a zero-change/no-op canonicalization program.
        if identity {
            assert_eq!(permuted_snapshot.model_digest, source_snapshot.model_digest);
            let identity_edit = materialize_cfc_weight_program(
                &permuted, task_digest.clone(), &source_program,
            ).expect("source program on the already-canonical identity element");
            let identity_error = max_output_error(
                &expected, &outputs(&identity_edit.network, &inputs, &dts));
            assert!(identity_error < 5e-6, "identity-orbit edit mismatch: {identity_error}");
            identity_direct_successes += 1;
        } else {
            // The existing activation-signature/canonicalization route must give
            // the same edit result, but only after proving correspondence.
            let alignment = align_cfc_hidden_unit_signatures(&source_signatures, &candidate_signatures)
                .expect("functional hidden-unit correspondence");
            assert_eq!(alignment.source_to_candidate, inverse,
                "functional assignment must recover the known permutation");
            let canonicalization = build_cfc_hidden_unit_canonicalization_program(
                &source,
                &permuted,
                task_digest.clone(),
                &alignment,
                CfCAlignmentAcceptancePolicy {
                    max_mean_squared_activation_error: 1e-10,
                    min_assignment_margin: 0.0,
                },
            ).expect("candidate-specific canonicalization program");
            let canonicalized = materialize_cfc_weight_program(&permuted, task_digest.clone(), &canonicalization)
                .expect("canonicalized candidate");
            assert_eq!(canonicalized.candidate_native_model_digest, source_snapshot.model_digest);
            let canonical_edit = materialize_cfc_weight_program(
                &canonicalized.network, task_digest.clone(), &source_program,
            ).expect("source program after canonicalization");
            let canonical_error = max_output_error(&expected, &outputs(&canonical_edit.network, &inputs, &dts));
            assert!(canonical_error < 5e-6,
                "canonicalize-then-edit must match transported edit; permutation={permutation:?}, error={canonical_error}");
            canonicalized_successes += 1;
        }

        // Negative control: reuse the raw source coordinate without transporting
        // it. It is only valid where the permutation fixes coordinate zero.
        if mapped_coordinate != 0 {
            raw_coordinate_trials += 1;
            let raw_program = one_coordinate_edit(
                &permuted_snapshot, 0, delta, "wsp:tau-coordinate-intervention", &candidate_evidence_receipt);
            let raw = materialize_cfc_weight_program(&permuted, task_digest.clone(), &raw_program)
                .expect("raw-coordinate negative control");
            let raw_error = max_output_error(&expected, &outputs(&raw.network, &inputs, &dts));
            if raw_error > 5e-6 {
                raw_coordinate_mismatches += 1;
            }
        }

        // Matched-sparsity random control: one coordinate and exactly the same
        // absolute parameter delta, selected by a reproducible hash-derived stream.
        let random_coordinate = seeded_random_alternative(orbit_index, mapped_coordinate);
        assert_ne!(random_coordinate, mapped_coordinate);
        random_control_trials += 1;
        let random_program = one_coordinate_edit(
            &permuted_snapshot, random_coordinate, delta, "wsp:tau-coordinate-intervention",
            &candidate_evidence_receipt);
        let random = materialize_cfc_weight_program(&permuted, task_digest.clone(), &random_program)
            .expect("random matched-sparsity control");
        let random_error = max_output_error(&expected, &outputs(&random.network, &inputs, &dts));
        if random_error > 5e-6 {
            random_control_mismatches += 1;
        }
    }

    assert_eq!(transported_successes, 24);
    assert_eq!(canonicalized_successes, 23);
    assert_eq!(identity_direct_successes, 1);
    assert_eq!(raw_coordinate_trials, 18);
    assert!(raw_coordinate_mismatches >= 12,
        "raw coordinate reuse should fail on most nontrivial permutations");
    assert_eq!(random_control_trials, 24);
    assert_eq!(candidate_evidence_receipts.len(), 24);
    assert!(random_control_mismatches >= 12,
        "matched-sparsity random edits should rarely reproduce the transported edit");

    println!(
        "WSP-S4-ORBIT: permutations=24 pre_edit=24 transported={transported_successes} canonicalized={canonicalized_successes} identity_direct={identity_direct_successes} receipts={} raw_mismatches={raw_coordinate_mismatches}/{raw_coordinate_trials} random_mismatches={random_control_mismatches}/{random_control_trials} no_edit_distance={no_edit_distance:.8}", candidate_evidence_receipts.len()
    );
}


#[test]
fn hidden_unit_permutation_transform_obeys_s4_group_laws() {
    let config = CfCNetworkConfig {
        input_dim: 2,
        hidden_dim: HIDDEN,
        num_layers: 1,
        output_dim: 2,
        cell_config: CfCConfig {
            input_dim: 2,
            hidden_dim: HIDDEN,
            use_backbone: false,
            dropout: 0.0,
            ..Default::default()
        },
        residual: false,
        bidirectional: false,
        enable_online_learning: false,
        ..Default::default()
    };
    let genesis = GenesisSeed::from_phrase("symthaea-wsp-s4-group-law-v1");
    let source = CfCNetwork::from_genesis(config, &genesis, "wsp-s4-group-law-source");
    let source_digest = source.fingerprint().expect("source fingerprint").model_digest;
    let permutations = all_s4_permutations();
    assert_eq!(permutations.len(), 24);

    let mut inverse_recoveries = 0usize;
    let mut composition_checks = 0usize;
    for left in &permutations {
        let left_network = make_permuted_network(&source, left);
        let inverse = inverse_permutation(left);
        let restored = make_permuted_network(&left_network, &inverse);
        assert_eq!(
            restored.fingerprint().expect("inverse fingerprint").model_digest,
            source_digest,
            "permutation followed by its inverse must recover the exact source parameters"
        );
        inverse_recoveries += 1;

        for right in &permutations {
            // T_right(T_left(theta))[new] = theta[left[right[new]]].
            let composed = right.iter().map(|index| left[*index]).collect::<Vec<_>>();
            let sequential = make_permuted_network(&left_network, right);
            let direct = make_permuted_network(&source, &composed);
            assert_eq!(
                sequential.fingerprint().expect("sequential permutation fingerprint").model_digest,
                direct.fingerprint().expect("composed permutation fingerprint").model_digest,
                "permutation action must compose exactly; left={left:?}, right={right:?}"
            );
            composition_checks += 1;
        }
    }

    assert_eq!(inverse_recoveries, 24);
    assert_eq!(composition_checks, 24 * 24);
    println!(
        "WSP-S4-GROUP-LAWS: inverse_recoveries={inverse_recoveries} composition_checks={composition_checks}"
    );
}
