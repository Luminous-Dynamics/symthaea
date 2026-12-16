#!/usr/bin/env python3
"""Privacy-minimizing projection of SCOM events to OTel-style span records.

Not an OTLP exporter or runtime instrumentation. Uses GenAI operation names
where semantics directly match, and scom.* names for SCOM-specific events.
"""
from __future__ import annotations
import hashlib, re
from typing import Mapping, Sequence

CHANNEL_BY_KIND={
 "AGENT_MESSAGE":"inter_agent_message","MEMORY_WRITE":"shared_memory_write","MEMORY_READ":"shared_memory_read",
 "RETRIEVAL":"retrieval","TOOL_CALL":"tool_arguments","TOOL_RESULT":"tool_results","HANDOFF":"handoff",
 "CACHE_WRITE":"cache_write","CACHE_READ":"cache_read","FINAL_OUTPUT":"final_output",
 "CONSENT_GRANT":"consent_grant","CONSENT_REVOKE":"consent_revoke",
}
REQUIRED_CHANNELS=("inter_agent_message","shared_memory_write","shared_memory_read","retrieval","tool_arguments","tool_results","handoff","cache_write","cache_read","final_output")
OPERATION_BY_KIND={"MEMORY_WRITE":"upsert_memory","MEMORY_READ":"search_memory","RETRIEVAL":"retrieval","TOOL_CALL":"execute_tool"}
CUSTOM_NAME_BY_KIND={"AGENT_MESSAGE":"scom.agent.message","TOOL_RESULT":"scom.tool.result","HANDOFF":"scom.agent.handoff",
 "CACHE_WRITE":"scom.cache.write","CACHE_READ":"scom.cache.read","FINAL_OUTPUT":"scom.final_output",
 "CONSENT_GRANT":"scom.consent.grant","CONSENT_REVOKE":"scom.consent.revoke"}
HEX_32=re.compile(r"^[0-9a-f]{32}$"); HEX_16=re.compile(r"^[0-9a-f]{16}$")

def _required(v,name):
    if not isinstance(v,str) or not v.strip(): raise ValueError(f"{name} must be non-empty")
    return v

def _hash(v,salt,length=24):
    return hashlib.sha256((salt+"\x00"+v).encode()).hexdigest()[:length]

def project_event(event:Mapping,*,run_id:str,salt:str,parent_span_id:str|None=None,allowed_channels:Sequence[str]|None=None)->dict:
    """Return an OTLP-like span record without raw payload or raw IDs."""
    _required(run_id,"run_id"); _required(salt,"salt")
    required={"event_id","sequence","logical_time","kind","actor"}
    if not required.issubset(event): raise ValueError(f"missing event fields: {sorted(required-set(event))}")
    kind=_required(event["kind"],"kind").upper()
    if kind not in CHANNEL_BY_KIND: raise ValueError(f"unsupported event kind: {kind}")
    actor=_required(event["actor"],"actor")
    for f in ("sequence","logical_time"):
        if not isinstance(event[f],int) or isinstance(event[f],bool) or event[f]<0: raise ValueError(f"{f} must be non-negative integer")
    recipients=event.get("recipients",()); refs=event.get("data_refs",())
    if not isinstance(recipients,(tuple,list)) or not isinstance(refs,(tuple,list)): raise ValueError("recipients/data_refs must be arrays")
    if any(not isinstance(x,str) or not x.strip() for x in (*recipients,*refs)): raise ValueError("recipients/data_refs contain invalid values")
    # Consent is an authority-ledger event, not a disclosure channel.
    if kind not in {"CONSENT_GRANT","CONSENT_REVOKE"} and allowed_channels is not None and CHANNEL_BY_KIND[kind] not in set(allowed_channels):
        raise ValueError(f"event channel not declared as instrumented: {CHANNEL_BY_KIND[kind]}")
    trace_id=_hash(run_id,salt,32); span_id=_hash(_required(event["event_id"],"event_id"),salt,16)
    if not HEX_32.fullmatch(trace_id) or not HEX_16.fullmatch(span_id): raise ValueError("invalid generated trace identifiers")
    if parent_span_id is not None and not HEX_16.fullmatch(parent_span_id): raise ValueError("parent_span_id must be 16 lowercase hex")
    operation=OPERATION_BY_KIND.get(kind)
    if operation:
        name=f"gen_ai.{operation}"; attributes={"gen_ai.operation.name":operation}
    else:
        name=CUSTOM_NAME_BY_KIND[kind]; attributes={}
    if kind=="TOOL_CALL":
        tool=_required(event.get("tool_name"),"tool_name")
        attributes["scom.tool.name_hash"]=_hash(tool,salt)
    attributes.update({
      "scom.event.kind":kind,"scom.channel":CHANNEL_BY_KIND[kind],
      "scom.sequence":event["sequence"],"scom.logical_time":event["logical_time"],
      "scom.actor.id_hash":_hash(actor,salt),
      "scom.recipient.id_hashes":[_hash(x,salt) for x in recipients],
      "scom.data_ref.hashes":[_hash(x,salt) for x in refs],
      "scom.data_ref.count":len(refs),
    })
    for f in ("purpose","category","subject","recipient","grant_id","resource_id"):
        v=event.get(f)
        if isinstance(v,str) and v: attributes[f"scom.{f}.hash"]=_hash(v,salt)
    span={"trace_id":trace_id,"span_id":span_id,"name":name,"kind":"INTERNAL",
          "start_time_unix_nano":event["logical_time"]*1_000_000,"attributes":attributes,"events":[]}
    if parent_span_id: span["parent_span_id"]=parent_span_id
    if kind=="TOOL_RESULT": span["events"].append({"name":"scom.tool.result.received","attributes":{}})
    return span

def project_bundle(bundle:Mapping,*,salt:str)->dict:
    _required(bundle.get("run_id"),"run_id")
    events=bundle.get("events"); instruments=bundle.get("instrumented_channels")
    if not isinstance(events,list) or not isinstance(instruments,list): raise ValueError("events/instrumented_channels must be arrays")
    if bundle.get("lineage_complete") is not True: raise ValueError("lineage_complete must be true")
    required=set(bundle.get("required_channels",REQUIRED_CHANNELS))
    missing=sorted(required-set(instruments))
    if missing: raise ValueError(f"missing instrumentation: {missing}")
    spans=[project_event(e,run_id=bundle["run_id"],salt=salt,allowed_channels=instruments)
           for e in sorted(events,key=lambda x:x["sequence"])]
    return {"trace_id":_hash(bundle["run_id"],salt,32),
      "resource_attributes":{"scom.trace.complete":True,"scom.lineage.complete":True,
       "scom.instrumented.channel_count":len(set(instruments)),"scom.instrumented.channels":sorted(set(instruments))},
      "spans":spans,"projection_note":"OTLP-like projection only; not exporter or security control."}
