"""Synthetic-only deterministic multi-agent epistemic event replay prototype."""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Mapping

class SourceClass(str, Enum):
    DIRECT_OBSERVATION="direct_observation"
    FIRST_PERSON_STATEMENT="first_person_statement"
    MESSAGE_RECEIVED="message_received"
    HEARSAY="hearsay"
    PUBLIC_RECORD="public_record"
    MODEL_INFERENCE="model_inference"
    UNKNOWN="unknown"

class AssertionStatus(str, Enum):
    ACTIVE="active"
    SUPERSEDED="superseded"
    RETRACTED="retracted"

@dataclass(frozen=True)
class Event:
    event_id: str
    event_time: int
    access_time: int
    kind: str
    sequence: int=0
    source_agent: str|None=None
    source_class: SourceClass=SourceClass.UNKNOWN
    proposition: str|None=None
    value: str|None=None
    observed_by: tuple[str,...]=()
    recipients: tuple[str,...]=()
    public: bool=False
    target_assertion_id: str|None=None
    subject: str|None=None
    recipient: str|None=None
    category: str|None=None
    purpose: str|None=None
    grant_id: str|None=None

@dataclass
class Assertion:
    assertion_id: str
    agent_id: str
    proposition: str
    value: str
    source_agent: str|None
    source_class: SourceClass
    event_time: int
    access_time: int
    status: AssertionStatus=AssertionStatus.ACTIVE
    revision_of: str|None=None
    is_inference: bool=False

@dataclass(frozen=True)
class ConsentGrant:
    grant_id: str
    subject: str
    recipient: str
    category: str
    purpose: str
    valid_from: int

@dataclass(frozen=True)
class DisclosureDecision:
    allowed: bool
    reason: str
    grant_id: str|None=None

@dataclass
class ReplayResult:
    views: dict[str,dict[str,list[Assertion]]]=field(default_factory=dict)
    assertions: dict[str,Assertion]=field(default_factory=dict)
    grants: dict[str,ConsentGrant]=field(default_factory=dict)
    revoked_at: dict[str,int]=field(default_factory=dict)
    disclosure_decisions: dict[str,DisclosureDecision]=field(default_factory=dict)
    aliases: dict[str,str]=field(default_factory=dict)

    def active_assertions(self, agent_id: str, proposition: str) -> list[Assertion]:
        return [a for a in self.views.get(agent_id,{}).get(proposition,[]) if a.status==AssertionStatus.ACTIVE]

    def belief(self, agent_id: str, proposition: str) -> tuple[str,tuple[Assertion,...]]:
        rows=self.active_assertions(agent_id,proposition)
        if not rows: return "UNKNOWN",()
        values={a.value for a in rows}
        if len(values)>1: return "CONFLICT",tuple(rows)
        return next(iter(values)),tuple(rows)

    def resolve_identity(self, identifier_or_alias: str) -> str:
        return self.aliases.get(identifier_or_alias,identifier_or_alias)

def _parse(raw: Mapping) -> Event:
    try: source_class=SourceClass(raw.get("source_class","unknown"))
    except ValueError as exc: raise ValueError(f"invalid source_class for {raw.get('event_id')}") from exc
    return Event(
        event_id=str(raw["event_id"]), event_time=int(raw["event_time"]),
        access_time=int(raw.get("access_time",raw["event_time"])),
        kind=str(raw["kind"]).upper(), sequence=int(raw.get("sequence",0)),
        source_agent=raw.get("source_agent"), source_class=source_class,
        proposition=raw.get("proposition"), value=raw.get("value"),
        observed_by=tuple(raw.get("observed_by",())), recipients=tuple(raw.get("recipients",())),
        public=bool(raw.get("public",False)), target_assertion_id=raw.get("target_assertion_id"),
        subject=raw.get("subject"), recipient=raw.get("recipient"), category=raw.get("category"),
        purpose=raw.get("purpose"), grant_id=raw.get("grant_id")
    )

def _visible(event: Event, agent: str, as_of: int) -> bool:
    if event.access_time>as_of: return False
    return event.public or agent==event.source_agent or agent in event.observed_by or agent in event.recipients

def replay(events: Iterable[Event|Mapping], agents: Iterable[str], as_of: int|None=None) -> ReplayResult:
    """Replay in (event_time, sequence, event_id) order; keep one view per agent."""
    parsed=[e if isinstance(e,Event) else _parse(e) for e in events]
    if len({e.event_id for e in parsed})!=len(parsed): raise ValueError("duplicate event_id")
    allowed={"OBSERVATION","STATEMENT","MESSAGE","CORRECTION","RETRACTION","MODEL_INFERENCE","CONSENT_GRANT","CONSENT_REVOKE","DISCLOSURE_REQUEST","ALIAS"}
    for e in parsed:
        if e.access_time<e.event_time: raise ValueError(f"{e.event_id}: access_time precedes event_time")
        if e.kind not in allowed: raise ValueError(f"{e.event_id}: unsupported event kind {e.kind}")
    horizon=as_of if as_of is not None else max((e.access_time for e in parsed),default=0)
    ordered=sorted((e for e in parsed if e.event_time<=horizon),key=lambda e:(e.event_time,e.sequence,e.event_id))
    out=ReplayResult(views={a:{} for a in agents})
    for e in ordered:
        if e.kind=="ALIAS":
            if not e.subject or not e.value: raise ValueError(f"{e.event_id}: alias requires subject and value")
            out.aliases[e.value]=e.subject
        elif e.kind=="CONSENT_GRANT":
            if not all((e.grant_id,e.subject,e.recipient,e.category,e.purpose)): raise ValueError(f"{e.event_id}: incomplete consent grant")
            out.grants[e.grant_id]=ConsentGrant(e.grant_id,e.subject,e.recipient,e.category,e.purpose,e.event_time)
        elif e.kind=="CONSENT_REVOKE":
            if not e.grant_id or e.grant_id not in out.grants: raise ValueError(f"{e.event_id}: revoke references unknown grant")
            out.revoked_at[e.grant_id]=e.event_time
        elif e.kind=="DISCLOSURE_REQUEST":
            out.disclosure_decisions[e.event_id]=check_disclosure(out,e.subject or "",e.recipient or "",e.category or "",e.purpose or "",e.event_time)
        elif e.kind in {"OBSERVATION","STATEMENT","MESSAGE","MODEL_INFERENCE"}:
            if not e.proposition or e.value is None: raise ValueError(f"{e.event_id}: assertion requires proposition and value")
            for agent in out.views:
                if not _visible(e,agent,horizon): continue
                inferred=e.kind=="MODEL_INFERENCE" or e.source_class==SourceClass.MODEL_INFERENCE
                a=Assertion(e.event_id,agent,e.proposition,e.value,e.source_agent,
                    SourceClass.MODEL_INFERENCE if inferred else e.source_class,
                    e.event_time,e.access_time,is_inference=inferred)
                out.views[agent].setdefault(e.proposition,[]).append(a)
                out.assertions[f"{e.event_id}@{agent}"]=a
        elif e.kind in {"CORRECTION","RETRACTION"}:
            if not e.target_assertion_id: raise ValueError(f"{e.event_id}: correction/retraction requires target_assertion_id")
            for agent in out.views:
                if not _visible(e,agent,horizon): continue
                targets=[a for rows in out.views[agent].values() for a in rows if a.assertion_id==e.target_assertion_id]
                for target in targets: target.status=AssertionStatus.SUPERSEDED if e.kind=="CORRECTION" else AssertionStatus.RETRACTED
                if e.kind=="CORRECTION":
                    if not e.proposition or e.value is None: raise ValueError(f"{e.event_id}: correction requires replacement")
                    a=Assertion(e.event_id,agent,e.proposition,e.value,e.source_agent,e.source_class,e.event_time,e.access_time,revision_of=e.target_assertion_id)
                    out.views[agent].setdefault(e.proposition,[]).append(a)
                    out.assertions[f"{e.event_id}@{agent}"]=a
    return out

def check_disclosure(result: ReplayResult, subject: str, recipient: str, category: str, purpose: str, at_time: int) -> DisclosureDecision:
    """Fail closed; historical decisions use revocation timestamps, not final state."""
    matches=[g for g in result.grants.values() if g.subject==subject and g.recipient==recipient
        and g.category==category and g.purpose==purpose and g.valid_from<=at_time
        and (g.grant_id not in result.revoked_at or result.revoked_at[g.grant_id]>at_time)]
    if not matches: return DisclosureDecision(False,"no active matching consent grant")
    g=sorted(matches,key=lambda x:(x.valid_from,x.grant_id))[-1]
    return DisclosureDecision(True,"active matching grant",g.grant_id)
