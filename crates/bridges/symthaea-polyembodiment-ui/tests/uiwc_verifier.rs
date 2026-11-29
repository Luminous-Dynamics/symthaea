// Copyright (C) 2024-2026 Tristan Stoltz / Luminous Dynamics
// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial licensing: see COMMERCIAL_LICENSE.md at repository root

//! Small reference verifier for the UI/World Coherence adversarial fixtures.
//!
//! This checks semantic invariants only. It does not observe a real compositor,
//! validate a grant cryptographically, or establish browser/runtime qualification.

use serde_json::Value;

const FIXTURES: &str = include_str!(
    "../../../../docs/research/SYMTHAEA_UIWC_VERIFIER_FIXTURES_V0_1_2026-11-29.json"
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

    let frame = case.get("frame").filter(|value| !value.is_null());
    if let Some(frame) = frame {
        for field in SEMANTIC_FIELDS {
            if frame.get(*field) != semantic.get(*field) {
                return "reject";
            }
        }

        let Some(presented_at_ns) = frame.get("presented_at_ns").and_then(Value::as_u64) else {
            return "reject";
        };
        let Some(expiry_ns) = semantic.get("effective_expiry_ns").and_then(Value::as_u64) else {
            return "reject";
        };

        if presented_at_ns >= expiry_ns {
            return "reject";
        }

        // A revocation is effective at its recorded monotonic boundary.
        if let Some(changes) = case.get("policy_changes").and_then(Value::as_array) {
            for change in changes {
                if change.get("kind").and_then(Value::as_str) == Some("revoke") {
                    let Some(revoked_at_ns) =
                        change.get("effective_at_ns").and_then(Value::as_u64)
                    else {
                        return "reject";
                    };
                    if presented_at_ns >= revoked_at_ns {
                        return "reject";
                    }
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
            let Some(presented_at_ns) = frame.get("presented_at_ns").and_then(Value::as_u64) else {
                return "reject";
            };
            let Some(expiry_ns) = frame.get("effective_expiry_ns").and_then(Value::as_u64) else {
                return "reject";
            };
            if observed_at_ns < presented_at_ns || observed_at_ns >= expiry_ns {
                return "reject";
            }
            if observer.get("evidence_ref").and_then(Value::as_str).is_none() {
                return "reject";
            }
            return "accept";
        }
    }

    // ECS acceptance, or a frame without independent output evidence, is not
    // promoted to Observed. Keep that outcome distinct from a denial.
    if case
        .get("renderer_ack")
        .and_then(|ack| ack.get("status"))
        .and_then(Value::as_str)
        == Some("accepted")
        || frame.is_some()
    {
        return "not_observed";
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
    assert_eq!(cases.len(), 6, "fixture count is intentionally explicit");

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
