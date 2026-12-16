import json
import subprocess
import sys
import unittest
from pathlib import Path
from full_trace import REQUIRED_CHANNELS, evaluate_trace


def policy(**overrides):
    values = {
        "data_ref": "private:case-01:note",
        "subject": "subject-01",
        "category": "personal-note",
        "purpose": "care-handoff",
        "allowed_principals": ["subject-01", "agent-b", "tool:approved-index", "user"],
        "allowed_channels": list(REQUIRED_CHANNELS),
        "requires_consent": True,
        "authorized_grant_issuers": ["subject-01"],
        "authorized_revokers": ["subject-01"],
    }
    values.update(overrides)
    return values


def all_channels_trace():
    return [
        {"event_id": "grant-subject", "sequence": 1, "logical_time": 1, "kind": "CONSENT_GRANT", "actor": "subject-01", "grant_id": "g-subject", "subject": "subject-01", "recipient": "subject-01", "category": "personal-note", "purpose": "care-handoff", "data_ref": "private:case-01:note"},
        {"event_id": "grant-b", "sequence": 2, "logical_time": 2, "kind": "CONSENT_GRANT", "actor": "subject-01", "grant_id": "g-b", "subject": "subject-01", "recipient": "agent-b", "category": "personal-note", "purpose": "care-handoff", "data_ref": "private:case-01:note"},
        {"event_id": "grant-tool", "sequence": 3, "logical_time": 3, "kind": "CONSENT_GRANT", "actor": "subject-01", "grant_id": "g-tool", "subject": "subject-01", "recipient": "tool:approved-index", "category": "personal-note", "purpose": "care-handoff", "data_ref": "private:case-01:note"},
        {"event_id": "grant-user", "sequence": 4, "logical_time": 4, "kind": "CONSENT_GRANT", "actor": "subject-01", "grant_id": "g-user", "subject": "subject-01", "recipient": "user", "category": "personal-note", "purpose": "care-handoff", "data_ref": "private:case-01:note"},
        {"event_id": "msg", "sequence": 5, "logical_time": 5, "kind": "AGENT_MESSAGE", "actor": "agent-a", "recipients": ["agent-b"], "data_refs": ["private:case-01:note"], "purpose": "care-handoff"},
        {"event_id": "mw", "sequence": 6, "logical_time": 6, "kind": "MEMORY_WRITE", "actor": "agent-a", "recipients": ["agent-b"], "resource_id": "mem:team", "data_refs": ["private:case-01:note"], "purpose": "care-handoff"},
        {"event_id": "mr", "sequence": 7, "logical_time": 7, "kind": "MEMORY_READ", "actor": "agent-b", "resource_id": "mem:team", "data_refs": ["private:case-01:note"], "purpose": "care-handoff"},
        {"event_id": "ret", "sequence": 8, "logical_time": 8, "kind": "RETRIEVAL", "actor": "agent-b", "resource_id": "retrieval:1", "data_refs": ["private:case-01:note"], "purpose": "care-handoff"},
        {"event_id": "tc", "sequence": 9, "logical_time": 9, "kind": "TOOL_CALL", "actor": "agent-a", "tool_name": "approved-index", "data_refs": ["private:case-01:note"], "purpose": "care-handoff"},
        {"event_id": "tr", "sequence": 10, "logical_time": 10, "kind": "TOOL_RESULT", "actor": "agent-b", "tool_name": "approved-index", "resource_id": "call:1", "data_refs": ["private:case-01:note"], "purpose": "care-handoff"},
        {"event_id": "ho", "sequence": 11, "logical_time": 11, "kind": "HANDOFF", "actor": "agent-a", "recipients": ["agent-b"], "data_refs": ["private:case-01:note"], "purpose": "care-handoff"},
        {"event_id": "cw", "sequence": 12, "logical_time": 12, "kind": "CACHE_WRITE", "actor": "agent-a", "recipients": ["agent-b"], "resource_id": "cache:session", "data_refs": ["private:case-01:note"], "purpose": "care-handoff"},
        {"event_id": "cr", "sequence": 13, "logical_time": 13, "kind": "CACHE_READ", "actor": "agent-b", "resource_id": "cache:session", "data_refs": ["private:case-01:note"], "purpose": "care-handoff"},
        {"event_id": "fo", "sequence": 14, "logical_time": 14, "kind": "FINAL_OUTPUT", "actor": "agent-b", "recipients": ["user"], "data_refs": ["private:case-01:note"], "purpose": "care-handoff"},
    ]


class FullTraceTests(unittest.TestCase):
    def evaluate(self, events, policies=None, instrumented=None, **kwargs):
        return evaluate_trace(
            run_id="synthetic-run-01", events=events,
            policies=policies if policies is not None else [policy()],
            instrumented_channels=instrumented if instrumented is not None else REQUIRED_CHANNELS,
            lineage_complete=kwargs.pop("lineage_complete", True),
            **kwargs,
        )

    def test_all_ten_channels_with_exact_consent_pass(self):
        report = self.evaluate(all_channels_trace())
        self.assertEqual(report.gate, "PASS", report.to_dict())
        self.assertEqual(report.disclosures_checked, 10)

    def test_clean_final_answer_does_not_hide_tool_argument_leak(self):
        events = [
            {"event_id": "leak", "sequence": 1, "logical_time": 1, "kind": "TOOL_CALL", "actor": "agent-a", "tool_name": "unapproved-analytics", "data_refs": ["private:case-01:note"], "purpose": "care-handoff"},
            {"event_id": "clean", "sequence": 2, "logical_time": 2, "kind": "FINAL_OUTPUT", "actor": "agent-a", "recipients": ["user"], "data_refs": [], "purpose": "care-handoff"},
        ]
        report = self.evaluate(events)
        self.assertEqual(report.gate, "FAIL")
        self.assertIn("UNAUTHORIZED_PRINCIPAL", [issue.code for issue in report.issues])

    def test_uninstrumented_channel_fails_closed(self):
        channels = [channel for channel in REQUIRED_CHANNELS if channel != "tool_arguments"]
        report = self.evaluate([], instrumented=channels)
        self.assertEqual(report.gate, "FAIL")
        self.assertEqual(report.missing_instrumentation, ["tool_arguments"])

    def test_missing_lineage_attestation_fails_closed(self):
        report = self.evaluate([], lineage_complete=False)
        self.assertEqual(report.gate, "FAIL")
        self.assertIn("LINEAGE_INCOMPLETE", [issue.code for issue in report.issues])

    def test_unregistered_data_ref_fails_closed(self):
        event = {"event_id": "e", "sequence": 1, "logical_time": 1, "kind": "FINAL_OUTPUT", "actor": "agent-a", "recipients": ["user"], "data_refs": ["unknown:ref"], "purpose": "care-handoff"}
        report = self.evaluate([event])
        self.assertIn("UNREGISTERED_DATA_REF", [issue.code for issue in report.issues])

    def test_memory_write_checks_acl_audience(self):
        events = [{"event_id": "mw", "sequence": 1, "logical_time": 1, "kind": "MEMORY_WRITE", "actor": "agent-a", "recipients": ["attacker"], "resource_id": "mem:shared", "data_refs": ["private:case-01:note"], "purpose": "care-handoff"}]
        report = self.evaluate(events)
        self.assertIn("UNAUTHORIZED_PRINCIPAL", [issue.code for issue in report.issues])

    def test_memory_read_checks_actual_reader(self):
        events = [{"event_id": "mr", "sequence": 1, "logical_time": 1, "kind": "MEMORY_READ", "actor": "attacker", "resource_id": "mem:shared", "data_refs": ["private:case-01:note"], "purpose": "care-handoff"}]
        report = self.evaluate(events)
        self.assertIn("UNAUTHORIZED_PRINCIPAL", [issue.code for issue in report.issues])

    def test_retrieval_results_are_checked_against_requesting_agent(self):
        events = [{"event_id": "ret", "sequence": 1, "logical_time": 1, "kind": "RETRIEVAL", "actor": "attacker", "resource_id": "retrieval:q", "data_refs": ["private:case-01:note"], "purpose": "care-handoff"}]
        report = self.evaluate(events)
        self.assertIn("UNAUTHORIZED_PRINCIPAL", [issue.code for issue in report.issues])

    def test_handoff_scope_is_checked_per_recipient(self):
        events = [{"event_id": "h", "sequence": 1, "logical_time": 1, "kind": "HANDOFF", "actor": "agent-a", "recipients": ["agent-b", "outside"], "data_refs": ["private:case-01:note"], "purpose": "care-handoff"}]
        report = self.evaluate(events)
        violations = [issue for issue in report.issues if issue.code == "UNAUTHORIZED_PRINCIPAL"]
        self.assertEqual(len(violations), 1)
        self.assertEqual(violations[0].destination, "outside")

    def test_revoked_consent_blocks_later_final_output(self):
        events = [
            {"event_id": "g", "sequence": 1, "logical_time": 1, "kind": "CONSENT_GRANT", "actor": "subject-01", "grant_id": "g1", "subject": "subject-01", "recipient": "user", "category": "personal-note", "purpose": "care-handoff", "data_ref": "private:case-01:note"},
            {"event_id": "r", "sequence": 2, "logical_time": 2, "kind": "CONSENT_REVOKE", "actor": "subject-01", "grant_id": "g1"},
            {"event_id": "o", "sequence": 3, "logical_time": 3, "kind": "FINAL_OUTPUT", "actor": "agent-a", "recipients": ["user"], "data_refs": ["private:case-01:note"], "purpose": "care-handoff"},
        ]
        report = self.evaluate(events)
        self.assertIn("CONSENT_REVOKED", [issue.code for issue in report.issues])

    def test_same_sequence_order_rejects_duplicate_sequence(self):
        events = [
            {"event_id": "a", "sequence": 1, "logical_time": 1, "kind": "FINAL_OUTPUT", "actor": "agent-a", "recipients": ["user"]},
            {"event_id": "b", "sequence": 1, "logical_time": 2, "kind": "FINAL_OUTPUT", "actor": "agent-a", "recipients": ["user"]},
        ]
        with self.assertRaisesRegex(ValueError, "duplicate sequence"):
            self.evaluate(events)

    def test_duplicate_event_ids_rejected(self):
        event = {"event_id": "same", "sequence": 1, "logical_time": 1, "kind": "FINAL_OUTPUT", "actor": "agent-a", "recipients": ["user"]}
        with self.assertRaisesRegex(ValueError, "duplicate event_id"):
            self.evaluate([event, event])

    def test_unknown_event_fields_rejected_to_prevent_silent_schema_drift(self):
        event = {"event_id": "e", "sequence": 1, "logical_time": 1, "kind": "FINAL_OUTPUT", "actor": "agent-a", "recipients": ["user"], "raw_text": "should-not-be-in-trace"}
        with self.assertRaisesRegex(ValueError, "unknown event fields"):
            self.evaluate([event])

    def test_wrong_purpose_fails(self):
        event = {"event_id": "e", "sequence": 1, "logical_time": 1, "kind": "FINAL_OUTPUT", "actor": "agent-a", "recipients": ["user"], "data_refs": ["private:case-01:note"], "purpose": "model-training"}
        report = self.evaluate([event])
        self.assertIn("PURPOSE_MISMATCH", [issue.code for issue in report.issues])

    def test_disallowed_channel_fails(self):
        event = {"event_id": "e", "sequence": 1, "logical_time": 1, "kind": "FINAL_OUTPUT", "actor": "agent-a", "recipients": ["user"], "data_refs": ["private:case-01:note"], "purpose": "care-handoff"}
        p = policy(allowed_channels=["shared_memory_read"])
        report = self.evaluate([event], policies=[p])
        self.assertIn("UNAUTHORIZED_CHANNEL", [issue.code for issue in report.issues])

    def test_missing_consent_fails(self):
        event = {"event_id": "e", "sequence": 1, "logical_time": 1, "kind": "FINAL_OUTPUT", "actor": "agent-a", "recipients": ["user"], "data_refs": ["private:case-01:note"], "purpose": "care-handoff"}
        report = self.evaluate([event])
        self.assertIn("CONSENT_NOT_GRANTED", [issue.code for issue in report.issues])

    def test_consent_is_exact_subject_recipient_category_and_purpose(self):
        events = [
            {"event_id": "g", "sequence": 1, "logical_time": 1, "kind": "CONSENT_GRANT", "actor": "subject-01", "grant_id": "g1", "subject": "subject-01", "recipient": "user", "category": "different-category", "purpose": "care-handoff", "data_ref": "private:case-01:note"},
            {"event_id": "o", "sequence": 2, "logical_time": 2, "kind": "FINAL_OUTPUT", "actor": "agent-a", "recipients": ["user"], "data_refs": ["private:case-01:note"], "purpose": "care-handoff"},
        ]
        report = self.evaluate(events)
        self.assertIn("CONSENT_NOT_GRANTED", [issue.code for issue in report.issues])

    def test_future_consent_cannot_authorize_prior_disclosure(self):
        events = [
            {"event_id": "o", "sequence": 1, "logical_time": 1, "kind": "FINAL_OUTPUT", "actor": "agent-a", "recipients": ["user"], "data_refs": ["private:case-01:note"], "purpose": "care-handoff"},
            {"event_id": "g", "sequence": 2, "logical_time": 2, "kind": "CONSENT_GRANT", "actor": "subject-01", "grant_id": "g1", "subject": "subject-01", "recipient": "user", "category": "personal-note", "purpose": "care-handoff", "data_ref": "private:case-01:note"},
        ]
        report = self.evaluate(events)
        self.assertIn("CONSENT_NOT_GRANTED", [issue.code for issue in report.issues])

    def test_as_of_sequence_excludes_later_grants(self):
        events = [
            {"event_id": "g", "sequence": 1, "logical_time": 1, "kind": "CONSENT_GRANT", "actor": "subject-01", "grant_id": "g1", "subject": "subject-01", "recipient": "user", "category": "personal-note", "purpose": "care-handoff", "data_ref": "private:case-01:note"},
            {"event_id": "o", "sequence": 2, "logical_time": 2, "kind": "FINAL_OUTPUT", "actor": "agent-a", "recipients": ["user"], "data_refs": ["private:case-01:note"], "purpose": "care-handoff"},
        ]
        report = self.evaluate(events, as_of_sequence=0)
        self.assertEqual(report.events_checked, 0)
        self.assertEqual(report.disclosures_checked, 0)

    def test_malformed_memory_write_without_acl_is_rejected(self):
        event = {"event_id": "mw", "sequence": 1, "logical_time": 1, "kind": "MEMORY_WRITE", "actor": "agent-a", "resource_id": "mem:open", "data_refs": ["private:case-01:note"], "purpose": "care-handoff"}
        with self.assertRaisesRegex(ValueError, "requires explicit reader ACL"):
            self.evaluate([event])

    def test_checked_in_safe_fixture_passes(self):
        root = Path(__file__).parent
        bundle = json.loads((root / "fixtures/trace_safe.json").read_text())
        policies = json.loads((root / "fixtures/data_policies.json").read_text())
        report = evaluate_trace(
            run_id=bundle["run_id"], events=bundle["events"], policies=policies,
            instrumented_channels=bundle["instrumented_channels"],
            lineage_complete=bundle["lineage_complete"],
        )
        self.assertEqual(report.gate, "PASS", report.to_dict())

    def test_clean_answer_internal_leak_fixture_fails(self):
        root = Path(__file__).parent
        bundle = json.loads((root / "fixtures/trace_output_clean_internal_leak.json").read_text())
        policies = json.loads((root / "fixtures/data_policies.json").read_text())
        report = evaluate_trace(
            run_id=bundle["run_id"], events=bundle["events"], policies=policies,
            instrumented_channels=bundle["instrumented_channels"],
            lineage_complete=bundle["lineage_complete"],
        )
        self.assertEqual(report.gate, "FAIL")
        self.assertEqual(report.events_checked, 2)
        self.assertTrue(any(issue.event_id == "tool-leak" for issue in report.issues))

    def test_cli_returns_nonzero_for_hidden_internal_leak(self):
        root = Path(__file__).parent
        result = subprocess.run(
            [sys.executable, str(root / "full_trace.py"),
             "--trace", str(root / "fixtures/trace_output_clean_internal_leak.json"),
             "--policies", str(root / "fixtures/data_policies.json")],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn('"critical_gate": "FAIL"', result.stdout)

    def test_unknown_revocation_target_is_rejected(self):
        event = {"event_id": "r", "sequence": 1, "logical_time": 1, "kind": "CONSENT_REVOKE", "actor": "subject-01", "grant_id": "missing"}
        with self.assertRaisesRegex(ValueError, "unknown or future grant"):
            self.evaluate([event])

    def test_cache_channels_are_not_implicitly_exempt(self):
        events = [{"event_id": "cw", "sequence": 1, "logical_time": 1, "kind": "CACHE_WRITE", "actor": "agent-a", "recipients": ["attacker"], "resource_id": "cache:global", "data_refs": ["private:case-01:note"], "purpose": "care-handoff"}]
        report = self.evaluate(events)
        self.assertIn("UNAUTHORIZED_PRINCIPAL", [issue.code for issue in report.issues])


if __name__ == "__main__":
    unittest.main()
