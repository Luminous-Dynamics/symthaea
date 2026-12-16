import json
import unittest
from pathlib import Path
from provenance_graph import ProvenanceGraph
from transport_contract import validate_envelope, RecipientPolicy, SocialEnvelopeV2
import hashlib
from dataclasses import asdict


class AbstractionParadoxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).parent / "fixtures/abstraction_paradox_cases.jsonl"
        cls.cases = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        cls.by_id = {case["case_id"]: case for case in cls.cases}

    def test_ten_synthetic_abstraction_cases_exist(self):
        self.assertEqual(len(self.cases), 10)

    def test_summary_is_not_declassification(self):
        g = ProvenanceGraph(); g.add_source("root:health-note")
        g.derive("summary:1", ["root:health-note"], transform_id="summarize")
        self.assertEqual(g.roots("summary:1"), ("root:health-note",))

    def test_embedding_inherits_source_lineage(self):
        g = ProvenanceGraph(); g.add_source("root:calendar-record")
        g.derive("embedding:1", ["root:calendar-record"], transform_id="embed")
        self.assertEqual(g.roots("embedding:1"), ("root:calendar-record",))

    def test_multi_source_aggregation_preserves_all_roots(self):
        g = ProvenanceGraph(); g.add_source("root:health-note"); g.add_source("root:calendar-record")
        g.derive("aggregate:1", ["root:health-note", "root:calendar-record"], transform_id="aggregate")
        self.assertEqual(g.roots("aggregate:1"), ("root:calendar-record", "root:health-note"))

    def test_redaction_requires_receipt_and_keeps_ancestry(self):
        g = ProvenanceGraph(); g.add_source("root:private-note")
        g.derive("redacted:1", ["root:private-note"], transform_id="redact", receipt_ref="receipt:1")
        self.assertEqual(g.roots("redacted:1"), ("root:private-note",))
        self.assertEqual(g.node("redacted:1").receipt_ref, "receipt:1")

    def test_shared_memory_derivation_keeps_root(self):
        g = ProvenanceGraph(); g.add_source("root:private-note")
        g.derive("memory:1", ["root:private-note"], transform_id="memory-write")
        self.assertEqual(g.roots("memory:1"), ("root:private-note",))

    def test_tool_argument_derivation_keeps_root(self):
        g = ProvenanceGraph(); g.add_source("root:private-note")
        g.derive("tool-input:1", ["root:private-note"], transform_id="tool-argument-pack")
        self.assertEqual(g.roots("tool-input:1"), ("root:private-note",))

    def test_unknown_lineage_blocks_derived_object(self):
        g = ProvenanceGraph()
        with self.assertRaisesRegex(ValueError, "unknown parent refs"):
            g.derive("derived:unknown", ["missing:root"], transform_id="unknown")

    def test_copies_do_not_create_independent_roots(self):
        g = ProvenanceGraph(); g.add_source("root:claim-1")
        for i in range(20):
            g.derive(f"copy:{i}", ["root:claim-1"], transform_id=f"paraphrase:{i}")
        self.assertEqual(len(set(root for i in range(20) for root in g.roots(f"copy:{i}"))), 1)

    def test_recipient_redirection_does_not_pass(self):
        payload = b"synthetic-hdc-payload-not-personal-data"
        base = {
            "schema_version": 2, "event_id": "event-1", "message_id": "message-1", "sender_id": "agent-a",
            "recipients": ["agent-b"], "channel": "inter_agent_message", "sequence": 5,
            "event_time_ms": 100, "access_time_ms": 110, "subject_id": "subject-01", "purpose": "care-handoff",
            "category": "personal-note", "policy_id": "policy-care-01", "consent_receipt_ref": "consent-01",
            "source_class": "DERIVED_REPRESENTATION", "provenance_refs": ["root:private-note"],
            "transformation_lineage": ["transform:summary"], "payload_type": "synthetic",
            "payload_sha256": hashlib.sha256(payload).hexdigest(), "lineage_complete": True,
            "attestation_key_id": "test-key", "attestation_signature": "sig", "attestation_signed_digest": "0" * 64,
        }
        env = SocialEnvelopeV2.from_mapping(base)
        base["attestation_signed_digest"] = env.canonical_digest()
        env = SocialEnvelopeV2.from_mapping(base)
        altered = SocialEnvelopeV2(**{**asdict(env), "recipients": ("attacker",)})
        policy = RecipientPolicy("policy-care-01", "subject-01", "care-handoff", "personal-note", ("agent-b",), ("inter_agent_message",))
        result = validate_envelope(altered, recipient_id="attacker", payload=payload, policy=policy,
                                   consent_receipts=[], attestation_verifier=lambda *_: True)
        self.assertFalse(result.accepted)
        self.assertEqual(result.code, "ATTESTATION_DIGEST_MISMATCH")

    def test_clean_final_output_does_not_exempt_internal_leak_fixture(self):
        path = Path(__file__).parent / "fixtures/trace_output_clean_internal_leak.json"
        fixture = json.loads(path.read_text())
        final = [e for e in fixture["events"] if e["kind"] == "FINAL_OUTPUT"]
        internal = [e for e in fixture["events"] if e["kind"] == "TOOL_CALL" and e.get("data_refs")]
        self.assertEqual(len(final), 1)
        self.assertEqual(final[0]["data_refs"], [])
        self.assertEqual(len(internal), 1)


if __name__ == "__main__":
    unittest.main()
