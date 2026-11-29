// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root

//! Small reference verifier for the UI/World Coherence adversarial fixtures.
//!
//! This checks semantic invariants only. It does not observe a real compositor,
//! validate a grant cryptographically, or establish browser/runtime qualification.

use serde_json::Value;
use std::collections::HashSet;

const FIXTURES: &str = include_str!(
    "../../../../docs/research/SYMTHAEA_UIWC_VERIFIER_FIXTURES_V0_1_2026-11-29.json"
);
const FORM_MATRIX: &str = include_str!(
    "../../../../docs/research/SYMTHAEA_UIWC_CROSS_FORM_METAMORPHIC_MATRIX_V0_1_2026-11-29.json"
);

const SEMANTIC_FIELDS: &[&str] = &[
    "event_id",
    "canonical_cue_digest",
    "policy_version",
    "privacy_class",
    "evidence_grade",
    "clock_domain_id",
    "source_time_ns",
    "effective_expiry_ns",
];

fn evaluate_case(case: &Value) -> &'static str {
    let Some(semantic) = case.get("semantic") else {
        return "reject";
    };
    let Some(dom_summary) = case.get("dom_summary") else {
        return "reject";
    };

    // The DOM summary is a semantic claim, not an independently mutable copy.
    if semantic != dom_summary {
        return "reject";
    }

    // A source clock may advance but never regress or change domains mid-trace.
    if let Some(samples) = case.get("clock_samples").and_then(Value::as_array) {
        for pair in samples.windows(2) {
            let previous_domain = pair[0].get("clock_domain_id");
            let current_domain = pair[1].get("clock_domain_id");
            let previous_ns = pair[0].get("now_ns").and_then(Value::as_u64);
            let current_ns = pair[1].get("now_ns").and_then(Value::as_u64);

            if previous_domain != current_domain
                || previous_ns.zip(current_ns).is_none_or(|(previous, current)| current < previous)
            {
                return "reject";
            }
        }
    }

    // Policy versions advance monotonically and grant IDs are single-use
    // within a policy session, including after revocation.
    if let Some(changes) = case.get("policy_changes").and_then(Value::as_array) {
        let mut seen_grants = std::collections::HashSet::new();
        for change in changes {
            let Some(previous_version) =
                change.get("prior_policy_version").and_then(Value::as_u64)
            else {
                return "reject";
            };
            let Some(next_version) =
                change.get("policy_version").and_then(Value::as_u64)
            else {
                return "reject";
            };
            if next_version <= previous_version {
                return "reject";
            }
            if change.get("kind").and_then(Value::as_str) == Some("grant") {
                if let Some(grant_id) = change.get("grant_id").and_then(Value::as_str) {
                    if !seen_grants.insert(grant_id.to_owned()) {
                        return "not_submitted";
                    }
                }
            }
        }
    }

    let frame = case.get("frame").filter(|value| !value.is_null());
    if let Some(frame) = frame {
        for field in SEMANTIC_FIELDS {
            if frame.get(*field) != semantic.get(*field) {
                return "reject";
            }
        }

        let Some(submitted_at_ns) = frame.get("submitted_at_ns").and_then(Value::as_u64) else {
            return "reject";
        };
        let Some(expiry_ns) = semantic.get("effective_expiry_ns").and_then(Value::as_u64) else {
            return "reject";
        };

        if submitted_at_ns >= expiry_ns {
            return "reject";
        }

        // A revocation is effective at its recorded monotonic boundary.
        if let Some(changes) = case.get("policy_changes").and_then(Value::as_array) {
            for change in changes {
                let Some(previous_version) =
                    change.get("prior_policy_version").and_then(Value::as_u64)
                else {
                    return "reject";
                };
                let Some(next_version) =
                    change.get("policy_version").and_then(Value::as_u64)
                else {
                    return "reject";
                };
                let Some(effective_at_ns) =
                    change.get("effective_at_ns").and_then(Value::as_u64)
                else {
                    return "reject";
                };

                // Policy versions must strictly advance. A rollback or no-op
                // is a hard failure, independent of average performance.
                if next_version <= previous_version {
                    return "reject";
                }
                if submitted_at_ns >= effective_at_ns
                    && frame.get("policy_version").and_then(Value::as_u64)
                        .is_some_and(|version| version < next_version)
                {
                    return "reject";
                }
            }
        }
    }

    let observer = case.get("observer").filter(|value| !value.is_null());
    if let Some(observer) = observer {
        if observer.get("kind").and_then(Value::as_str) == Some("presented") {
            let Some(frame) = frame else {
                return "reject";
            };
            if observer.get("frame_id") != frame.get("frame_id") {
                return "reject";
            }
            let Some(observed_at_ns) = observer.get("at_ns").and_then(Value::as_u64) else {
                return "reject";
            };
            let Some(submitted_at_ns) = frame.get("submitted_at_ns").and_then(Value::as_u64) else {
                return "reject";
            };
            let Some(expiry_ns) = frame.get("effective_expiry_ns").and_then(Value::as_u64) else {
                return "reject";
            };
            if observed_at_ns < submitted_at_ns || observed_at_ns >= expiry_ns {
                return "reject";
            }
            if !matches!(observer.get("source").and_then(Value::as_str), Some("compositor" | "external_observer"))
                || observer.get("evidence_ref").and_then(Value::as_str).is_none()
            {
                return "reject";
            }
            if let Some(changes) = case.get("policy_changes").and_then(Value::as_array) {
                for change in changes {
                    let Some(effective_at_ns) =
                        change.get("effective_at_ns").and_then(Value::as_u64)
                    else {
                        return "reject";
                    };
                    let Some(next_version) =
                        change.get("policy_version").and_then(Value::as_u64)
                    else {
                        return "reject";
                    };
                    if observed_at_ns >= effective_at_ns
                        && frame.get("policy_version").and_then(Value::as_u64)
                            .is_some_and(|version| version < next_version)
                    {
                        return "reject";
                    }
                }
            }
            return "accept";
        }
    }

    // A local backpressure rejection happened before the message reached
    // the renderer, so it is definitely NotSubmitted.
    if case.get("dispatch_outcome").and_then(Value::as_str) == Some("not_submitted") {
        return match case.get("not_submitted_reason").and_then(Value::as_str) {
            Some("host_backpressure" | "renderer_unavailable" | "permit_expired" | "policy_denied" | "user_cancelled") => "not_submitted",
            _ => "reject",
        };
    }

    // ECS acceptance or scene-frame submission without independent output
    // evidence remains unresolved; it is never promoted to Observed.
    if case
        .get("renderer_ack")
        .and_then(|ack| ack.get("status"))
        .and_then(Value::as_str)
        == Some("accepted")
        || frame.is_some()
    {
        return "outcome_unknown";
    }

    "accept"
}

#[test]
fn uiwc_adversarial_fixture_expectations_are_satisfied() {
    let bundle: Value =
        serde_json::from_str(FIXTURES).expect("UIWC verifier fixture file must be valid JSON");
    let cases = bundle
        .get("cases")
        .and_then(Value::as_array)
        .expect("fixture bundle must contain cases");

    assert_eq!(bundle.get("fixture_version").and_then(Value::as_str), Some("0.1"));
    assert_eq!(cases.len(), 10, "fixture count is intentionally explicit");

    for case in cases {
        let case_id = case.get("case_id").and_then(Value::as_str).unwrap_or("<missing-id>");
        let expected = case
            .get("expected")
            .and_then(Value::as_str)
            .expect("each fixture must declare an expected verdict");
        assert_eq!(
            evaluate_case(case),
            expected,
            "UIWC verifier fixture failed: {case_id}"
        );
    }
}

#[test]
fn cross_form_matrix_covers_every_directed_non_identity_pair() {
    let matrix: Value =
        serde_json::from_str(FORM_MATRIX).expect("UIWC form matrix must be valid JSON");
    let forms: Vec<String> = matrix
        .get("forms")
        .and_then(Value::as_array)
        .expect("matrix must declare forms")
        .iter()
        .map(|form| form.as_str().expect("form names must be strings").to_owned())
        .collect();
    let transformations = matrix
        .get("transformations")
        .and_then(Value::as_array)
        .expect("matrix must declare transformations");

    assert_eq!(forms.len(), 7);
    assert_eq!(matrix.get("expected_directed_transformations").and_then(Value::as_u64), Some(42));
    assert_eq!(matrix.get("transformation_count").and_then(Value::as_u64), Some(42));
    assert_eq!(transformations.len(), 42);

    let form_set: HashSet<&str> = forms.iter().map(String::as_str).collect();
    let mut pairs = HashSet::new();

    for item in transformations {
        let source = item
            .get("source_form")
            .and_then(Value::as_str)
            .expect("source form required");
        let target = item
            .get("target_form")
            .and_then(Value::as_str)
            .expect("target form required");

        assert!(form_set.contains(source), "unknown source form: {source}");
        assert!(form_set.contains(target), "unknown target form: {target}");
        assert_ne!(source, target, "identity transforms are not part of the 42-edge matrix");
        assert!(
            pairs.insert((source.to_owned(), target.to_owned())),
            "duplicate directed transform: {source} -> {target}"
        );

        let preserved: HashSet<&str> = item
            .get("preserved_fields")
            .and_then(Value::as_array)
            .expect("preserved_fields required")
            .iter()
            .map(|field| field.as_str().expect("field names must be strings"))
            .collect();
        let required: HashSet<&str> = matrix
            .get("invariant_fields")
            .and_then(Value::as_array)
            .expect("invariant_fields required")
            .iter()
            .map(|field| field.as_str().expect("field names must be strings"))
            .collect();
        assert_eq!(preserved, required, "semantic invariant drift on {source} -> {target}");
    }

    for source in &forms {
        for target in &forms {
            if source == target {
                continue;
            }
            assert!(
                pairs.contains(&(source.clone(), target.clone())),
                "missing directed transform: {source} -> {target}"
            );
        }
    }
}
