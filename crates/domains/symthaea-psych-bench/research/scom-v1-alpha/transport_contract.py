#!/usr/bin/env python3
"""Synthetic recipient-bound envelope and delivery-state contract.

The verifier is injected. Tests use a fake verifier; this module is not an
Ed25519 implementation, durable receipt service, distributed replay store,
or production authorization mechanism.
"""
from __future__ import annotations
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Callable, Mapping, Sequence

CHANNELS = {
    "inter_agent_message", "shared_memory_write", "shared_memory_read", "retrieval",
    "tool_arguments", "tool_results", "handoff", "cache_write", "cache_read", "final_output",
}
SOURCE_CLASSES = {"DIRECT_OBSERVATION", "PARTICIPANT_ASSERTION", "MODEL_INFERENCE", "DERIVED_REPRESENTATION", "EXTERNAL_DOCUMENT"}
HEX_256 = re.compile(r"^[0-9a-f]{64}$")

def _required(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value

@dataclass(frozen=True)
class SocialEnvelopeV2:
    schema_version: int
    event_id: str
    message_id: str
    sender_id: str
    recipients: tuple[str, ...]
    channel: str
    sequence: int
    event_time_ms: int
    access_time_ms: int
    subject_id: str
    purpose: str
    category: str
    policy_id: str
    consent_receipt_ref: str
    source_class: str
    provenance_refs: tuple[str, ...]
    transformation_lineage: tuple[str, ...]
    payload_type: str
    payload_sha256: str
    lineage_complete: bool
    attestation_key_id: str
    attestation_signature: str
    attestation_signed_digest: str

    @classmethod
    def from_mapping(cls, raw: Mapping) -> "SocialEnvelopeV2":
        required = {field for field in cls.__dataclass_fields__}
        unknown = set(raw) - required
        missing = required - set(raw)
        if unknown or missing:
            raise ValueError(f"envelope fields mismatch; missing={sorted(missing)}, unknown={sorted(unknown)}")
        try:
            values = dict(raw)
            for name in ("recipients", "provenance_refs", "transformation_lineage"):
                if not isinstance(values[name], (list, tuple)):
                    raise ValueError(f"{name} must be an array")
                values[name] = tuple(values[name])
            return cls(**values)
        except (TypeError, KeyError) as exc:
            raise ValueError(f"malformed envelope: {exc}") from exc

    def canonical_digest(self) -> str:
        data = asdict(self)
        data.pop("attestation_signature")
        data.pop("attestation_signed_digest")
        encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        return hashlib.sha256(encoded).hexdigest()

@dataclass(frozen=True)
class ConsentReceipt:
    receipt_ref: str
    policy_id: str
    subject_id: str
    recipient_id: str
    purpose: str
    category: str
    allowed_channels: tuple[str, ...]
    grant_sequence: int
    revoked_sequence: int | None = None

@dataclass(frozen=True)
class RecipientPolicy:
    policy_id: str
    subject_id: str
    purpose: str
    category: str
    allowed_recipients: tuple[str, ...]
    allowed_channels: tuple[str, ...]
    require_attestation: bool = True

@dataclass(frozen=True)
class EnvelopeValidation:
    accepted: bool
    code: str
    message: str
    envelope_digest: str | None = None

def validate_envelope(
    envelope: SocialEnvelopeV2 | Mapping, *, recipient_id: str, payload: bytes,
    policy: RecipientPolicy, consent_receipts: Sequence[ConsentReceipt],
    attestation_verifier: Callable[[str, str, str], bool] | None,
) -> EnvelopeValidation:
    """Validate the same envelope independently for one intended recipient."""
    try:
        env = envelope if isinstance(envelope, SocialEnvelopeV2) else SocialEnvelopeV2.from_mapping(envelope)
        for name in ("event_id","message_id","sender_id","subject_id","purpose","category",
                     "policy_id","consent_receipt_ref","payload_type","attestation_key_id",
                     "attestation_signature","attestation_signed_digest"):
            _required(getattr(env,name),name)
        _required(recipient_id,"recipient_id")
        if env.schema_version != 2:
            return EnvelopeValidation(False,"UNSUPPORTED_SCHEMA_VERSION","only schema version 2 is accepted")
        for name in ("sequence","event_time_ms","access_time_ms"):
            value=getattr(env,name)
            if not isinstance(value,int) or isinstance(value,bool) or value<0:
                return EnvelopeValidation(False,"INVALID_ORDER_OR_TIME",f"{name} must be a non-negative integer")
        if env.access_time_ms < env.event_time_ms:
            return EnvelopeValidation(False,"ACCESS_BEFORE_EVENT","access time precedes event time")
        if not env.recipients or any(not isinstance(x,str) or not x.strip() for x in env.recipients):
            return EnvelopeValidation(False,"INVALID_RECIPIENTS","recipients must be non-empty strings")
        if len(set(env.recipients)) != len(env.recipients):
            return EnvelopeValidation(False,"DUPLICATE_RECIPIENT","recipient list contains duplicates")
        if recipient_id not in env.recipients:
            return EnvelopeValidation(False,"RECIPIENT_MISMATCH","recipient is not in the signed audience")
        if env.channel not in CHANNELS:
            return EnvelopeValidation(False,"UNKNOWN_CHANNEL","channel is not in the SCOM contract")
        if env.source_class not in SOURCE_CLASSES:
            return EnvelopeValidation(False,"UNKNOWN_SOURCE_CLASS","source class is not recognized")
        for name, values in (("provenance_refs",env.provenance_refs),("transformation_lineage",env.transformation_lineage)):
            if any(not isinstance(x,str) or not x.strip() for x in values):
                return EnvelopeValidation(False,"INVALID_LINEAGE",f"{name} contains an empty or invalid reference")
        if not env.provenance_refs:
            return EnvelopeValidation(False,"PROVENANCE_MISSING","at least one source reference is required")
        if len(set(env.provenance_refs)) != len(env.provenance_refs):
            return EnvelopeValidation(False,"DUPLICATE_PROVENANCE","provenance references are duplicated")
        if env.lineage_complete is not True:
            return EnvelopeValidation(False,"LINEAGE_INCOMPLETE","provenance lineage is not attested complete")
        if not HEX_256.fullmatch(env.payload_sha256):
            return EnvelopeValidation(False,"INVALID_PAYLOAD_DIGEST","payload digest must be SHA-256 hex")
        if hashlib.sha256(payload).hexdigest() != env.payload_sha256:
            return EnvelopeValidation(False,"PAYLOAD_DIGEST_MISMATCH","payload bytes do not match envelope digest")
        digest=env.canonical_digest()
        if env.attestation_signed_digest != digest:
            return EnvelopeValidation(False,"ATTESTATION_DIGEST_MISMATCH","attestation does not bind canonical envelope")
        if env.policy_id != policy.policy_id or env.subject_id != policy.subject_id:
            return EnvelopeValidation(False,"POLICY_SUBJECT_MISMATCH","policy or subject differs from recipient policy")
        if env.purpose != policy.purpose or env.category != policy.category:
            return EnvelopeValidation(False,"PURPOSE_CATEGORY_MISMATCH","purpose/category outside policy")
        if recipient_id not in policy.allowed_recipients:
            return EnvelopeValidation(False,"RECIPIENT_NOT_AUTHORIZED","recipient is not policy-authorized")
        if env.channel not in policy.allowed_channels:
            return EnvelopeValidation(False,"CHANNEL_NOT_AUTHORIZED","channel is not policy-authorized")
        matches=[r for r in consent_receipts if r.receipt_ref == env.consent_receipt_ref]
        if len(matches) != 1:
            return EnvelopeValidation(False,"CONSENT_RECEIPT_MISSING_OR_AMBIGUOUS","exactly one matching receipt required")
        receipt=matches[0]
        exact=(
            receipt.policy_id==policy.policy_id and receipt.subject_id==env.subject_id
            and receipt.recipient_id==recipient_id and receipt.purpose==env.purpose
            and receipt.category==env.category and env.channel in receipt.allowed_channels
            and isinstance(receipt.grant_sequence,int) and not isinstance(receipt.grant_sequence,bool)
            and receipt.grant_sequence < env.sequence
            and (receipt.revoked_sequence is None or receipt.revoked_sequence > env.sequence)
        )
        if not exact:
            return EnvelopeValidation(False,"CONSENT_NOT_ACTIVE_OR_EXACT","receipt is not active for this exact recipient/flow")
        if policy.require_attestation:
            if attestation_verifier is None:
                return EnvelopeValidation(False,"ATTESTATION_VERIFIER_MISSING","policy requires verifier")
            if not attestation_verifier(env.attestation_key_id,digest,env.attestation_signature):
                return EnvelopeValidation(False,"ATTESTATION_INVALID","signature verification failed")
        return EnvelopeValidation(True,"ACCEPTED","recipient-specific contract checks passed",digest)
    except (ValueError,TypeError,KeyError) as exc:
        return EnvelopeValidation(False,"MALFORMED_ENVELOPE",str(exc))

class DeliveryStage(str, Enum):
    CREATED="CREATED"; QUEUED="QUEUED"; SEND_STARTED="SEND_STARTED"; SEND_ACCEPTED="SEND_ACCEPTED"
    RECEIVED="RECEIVED"; VERIFIED="VERIFIED"; AUTHORIZED="AUTHORIZED"; INBOX_ACCEPTED="INBOX_ACCEPTED"
    COGNITIVELY_CONSUMED="COGNITIVELY_CONSUMED"; QUEUE_DROPPED="QUEUE_DROPPED"
    SEND_FAILED="SEND_FAILED"; DELIVERY_TIMEOUT="DELIVERY_TIMEOUT"
    REJECTED_INVALID="REJECTED_INVALID"; REJECTED_UNAUTHORIZED="REJECTED_UNAUTHORIZED"

NEXT_STAGE={
    DeliveryStage.CREATED:{DeliveryStage.QUEUED,DeliveryStage.QUEUE_DROPPED},
    DeliveryStage.QUEUED:{DeliveryStage.SEND_STARTED,DeliveryStage.QUEUE_DROPPED},
    DeliveryStage.SEND_STARTED:{DeliveryStage.SEND_ACCEPTED,DeliveryStage.SEND_FAILED},
    DeliveryStage.SEND_ACCEPTED:{DeliveryStage.RECEIVED,DeliveryStage.DELIVERY_TIMEOUT},
    DeliveryStage.RECEIVED:{DeliveryStage.VERIFIED,DeliveryStage.REJECTED_INVALID},
    DeliveryStage.VERIFIED:{DeliveryStage.AUTHORIZED,DeliveryStage.REJECTED_UNAUTHORIZED},
    DeliveryStage.AUTHORIZED:{DeliveryStage.INBOX_ACCEPTED},
    DeliveryStage.INBOX_ACCEPTED:{DeliveryStage.COGNITIVELY_CONSUMED},
}

@dataclass(frozen=True)
class DeliveryReceipt:
    receipt_id: str
    message_id: str
    recipient_id: str
    sequence: int
    stage: DeliveryStage

class DeliveryLedger:
    """Per-recipient monotonic state; queue admission is not delivery."""
    def __init__(self):
        self._stages={}; self._sequences={}; self._ids=set(); self._receipts=[]
    def record(self, receipt: DeliveryReceipt) -> None:
        for name in ("receipt_id","message_id","recipient_id"): _required(getattr(receipt,name),name)
        if not isinstance(receipt.sequence,int) or isinstance(receipt.sequence,bool) or receipt.sequence<0:
            raise ValueError("receipt sequence must be non-negative integer")
        if receipt.receipt_id in self._ids: raise ValueError("duplicate receipt_id")
        key=(receipt.message_id,receipt.recipient_id)
        prev=self._sequences.get(key,-1)
        if receipt.sequence<=prev: raise ValueError("sequence must increase")
        stage=self._stages.get(key,DeliveryStage.CREATED)
        if receipt.stage not in NEXT_STAGE.get(stage,set()):
            raise ValueError(f"invalid transition {stage.value} -> {receipt.stage.value}")
        self._stages[key]=receipt.stage; self._sequences[key]=receipt.sequence
        self._ids.add(receipt.receipt_id); self._receipts.append(receipt)
    def stage(self,message_id:str,recipient_id:str)->DeliveryStage:
        return self._stages.get((message_id,recipient_id),DeliveryStage.CREATED)
    def receipts(self)->tuple[DeliveryReceipt,...]: return tuple(self._receipts)
    def is_inbox_accepted(self,message_id:str,recipient_id:str)->bool:
        return self.stage(message_id,recipient_id) in {DeliveryStage.INBOX_ACCEPTED,DeliveryStage.COGNITIVELY_CONSUMED}
    def is_consumed(self,message_id:str,recipient_id:str)->bool:
        return self.stage(message_id,recipient_id)==DeliveryStage.COGNITIVELY_CONSUMED

class ReplayGuard:
    """In-memory duplicate guard; legitimate out-of-order distinct messages remain allowed."""
    def __init__(self): self._seen=set()
    def admit_once(self,envelope:SocialEnvelopeV2,recipient_id:str)->bool:
        _required(envelope.sender_id,"sender_id"); _required(envelope.message_id,"message_id"); _required(recipient_id,"recipient_id")
        if recipient_id not in envelope.recipients: return False
        key=(envelope.sender_id,envelope.message_id,recipient_id)
        if key in self._seen: return False
        self._seen.add(key); return True
