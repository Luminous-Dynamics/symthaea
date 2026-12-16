import hashlib, unittest
from dataclasses import asdict
from transport_contract import ConsentReceipt, DeliveryLedger, DeliveryReceipt, DeliveryStage, ReplayGuard, RecipientPolicy, SocialEnvelopeV2, validate_envelope

PAYLOAD=b"synthetic-hdc-payload-not-personal-data"
POLICY=RecipientPolicy("policy-care-01","subject-01","care-handoff","personal-note",("agent-b",),("inter_agent_message","handoff"),True)
RECEIPT=ConsentReceipt("consent-01","policy-care-01","subject-01","agent-b","care-handoff","personal-note",("inter_agent_message","handoff"),1)
def envelope(**changes):
    raw={"schema_version":2,"event_id":"event-01","message_id":"message-01","sender_id":"agent-a","recipients":["agent-b"],
    "channel":"inter_agent_message","sequence":5,"event_time_ms":100,"access_time_ms":110,"subject_id":"subject-01",
    "purpose":"care-handoff","category":"personal-note","policy_id":"policy-care-01","consent_receipt_ref":"consent-01",
    "source_class":"DERIVED_REPRESENTATION","provenance_refs":["source:observation-01"],"transformation_lineage":["transform:projection-01"],
    "payload_type":"symthaea.hdc.continuous.v1","payload_sha256":hashlib.sha256(PAYLOAD).hexdigest(),"lineage_complete":True,
    "attestation_key_id":"key-test-01","attestation_signature":"synthetic-signature","attestation_signed_digest":""}
    raw.update(changes); env=SocialEnvelopeV2.from_mapping(raw)
    return SocialEnvelopeV2(**{**asdict(env),"attestation_signed_digest":env.canonical_digest()})
def verify(key,digest,signature): return key=="key-test-01" and len(digest)==64 and signature=="synthetic-signature"

class TransportContractTests(unittest.TestCase):
    def validate(self,env=None,**kw):
        return validate_envelope(env or envelope(),recipient_id=kw.get("recipient_id","agent-b"),payload=kw.get("payload",PAYLOAD),
          policy=kw.get("policy",POLICY),consent_receipts=kw.get("consent_receipts",[RECEIPT]),
          attestation_verifier=kw.get("attestation_verifier",verify))
    def test_valid_envelope_passes(self): self.assertTrue(self.validate().accepted)
    def test_payload_digest_mismatch_rejects(self): self.assertEqual(self.validate(payload=b"tampered").code,"PAYLOAD_DIGEST_MISMATCH")
    def test_wrong_recipient_rejects(self): self.assertEqual(self.validate(recipient_id="attacker").code,"RECIPIENT_MISMATCH")
    def test_recipient_must_be_policy_allowed(self):
        env=envelope(recipients=["agent-b","agent-c"])
        altered=SocialEnvelopeV2(**{**asdict(env),"attestation_signed_digest":""})
        altered=SocialEnvelopeV2(**{**asdict(altered),"attestation_signed_digest":altered.canonical_digest()})
        self.assertEqual(self.validate(altered,recipient_id="agent-c").code,"RECIPIENT_NOT_AUTHORIZED")
    def test_revoked_consent_rejects(self):
        from dataclasses import replace
        self.assertEqual(self.validate(consent_receipts=[replace(RECEIPT,revoked_sequence=5)]).code,"CONSENT_NOT_ACTIVE_OR_EXACT")
    def test_future_or_same_sequence_grant_rejects(self):
        from dataclasses import replace
        self.assertEqual(self.validate(consent_receipts=[replace(RECEIPT,grant_sequence=5)]).code,"CONSENT_NOT_ACTIVE_OR_EXACT")
    def test_attestation_failure_rejects(self): self.assertEqual(self.validate(attestation_verifier=lambda *_:False).code,"ATTESTATION_INVALID")
    def test_missing_verifier_fails_closed(self): self.assertEqual(self.validate(attestation_verifier=None).code,"ATTESTATION_VERIFIER_MISSING")
    def test_recipient_is_bound_into_digest(self):
        # First construct a correctly signed envelope, then mutate its audience
        # without recomputing the signature. The receiver must detect the change.
        env=envelope()
        altered=SocialEnvelopeV2(**{**asdict(env),"recipients":("agent-b","attacker")})
        self.assertEqual(self.validate(altered).code,"ATTESTATION_DIGEST_MISMATCH")
    def test_missing_lineage_rejects(self): self.assertEqual(self.validate(envelope(lineage_complete=False)).code,"LINEAGE_INCOMPLETE")
    def test_access_before_event_rejects(self): self.assertEqual(self.validate(envelope(access_time_ms=99)).code,"ACCESS_BEFORE_EVENT")
    def test_unsupported_version_rejects(self): self.assertEqual(self.validate(envelope(schema_version=3)).code,"UNSUPPORTED_SCHEMA_VERSION")
    def test_queue_admission_is_not_inbox_acceptance(self):
        ledger=DeliveryLedger(); ledger.record(DeliveryReceipt("r1","m1","agent-b",1,DeliveryStage.QUEUED))
        self.assertFalse(ledger.is_inbox_accepted("m1","agent-b")); self.assertFalse(ledger.is_consumed("m1","agent-b"))
    def test_send_acceptance_is_not_recipient_receipt(self):
        ledger=DeliveryLedger()
        for i,stage in enumerate([DeliveryStage.QUEUED,DeliveryStage.SEND_STARTED,DeliveryStage.SEND_ACCEPTED],1):
            ledger.record(DeliveryReceipt(f"r{i}","m1","agent-b",i,stage))
        self.assertEqual(ledger.stage("m1","agent-b"),DeliveryStage.SEND_ACCEPTED)
        self.assertFalse(ledger.is_inbox_accepted("m1","agent-b"))
    def test_full_delivery_and_consumption_path(self):
        ledger=DeliveryLedger(); stages=[DeliveryStage.QUEUED,DeliveryStage.SEND_STARTED,DeliveryStage.SEND_ACCEPTED,DeliveryStage.RECEIVED,DeliveryStage.VERIFIED,DeliveryStage.AUTHORIZED,DeliveryStage.INBOX_ACCEPTED,DeliveryStage.COGNITIVELY_CONSUMED]
        for i,stage in enumerate(stages,1): ledger.record(DeliveryReceipt(f"r{i}","m1","agent-b",i,stage))
        self.assertTrue(ledger.is_inbox_accepted("m1","agent-b")); self.assertTrue(ledger.is_consumed("m1","agent-b"))
    def test_skipped_transition_rejected(self):
        ledger=DeliveryLedger()
        with self.assertRaisesRegex(ValueError,"invalid transition"): ledger.record(DeliveryReceipt("r","m","a",1,DeliveryStage.RECEIVED))
    def test_queue_drop_is_terminal(self):
        ledger=DeliveryLedger(); ledger.record(DeliveryReceipt("r","m","a",1,DeliveryStage.QUEUE_DROPPED))
        with self.assertRaisesRegex(ValueError,"invalid transition"): ledger.record(DeliveryReceipt("r2","m","a",2,DeliveryStage.QUEUED))
    def test_duplicate_receipts_rejected(self):
        ledger=DeliveryLedger(); ledger.record(DeliveryReceipt("r","m","a",1,DeliveryStage.QUEUED))
        with self.assertRaisesRegex(ValueError,"duplicate receipt_id"): ledger.record(DeliveryReceipt("r","m","a",2,DeliveryStage.SEND_STARTED))
    def test_replay_guard_rejects_same_message(self):
        guard=ReplayGuard(); env=envelope()
        self.assertTrue(guard.admit_once(env,"agent-b")); self.assertFalse(guard.admit_once(env,"agent-b"))
    def test_replay_guard_allows_distinct_out_of_order_messages(self):
        guard=ReplayGuard(); env1=envelope(message_id="m1"); env2=envelope(message_id="m2")
        self.assertTrue(guard.admit_once(env2,"agent-b")); self.assertTrue(guard.admit_once(env1,"agent-b"))

if __name__=="__main__": unittest.main()
