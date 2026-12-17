#!/usr/bin/env python3
"""Build an entirely synthetic PDOM trace + evidence bundle for local tests."""
from __future__ import annotations
import hashlib
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from pdom_build_demo_bundle_v0_1 import build_fixture as build_base_fixture
from pdom_trace_adapter_v0_1 import normalize_trace_bytes


def add(index,bundle,aid,role,path,parents=None):
    target=bundle/path
    index["artifacts"].append({
        "artifact_id":aid,"path":path,
        "sha256":hashlib.sha256(target.read_bytes()).hexdigest(),
        "media_type":"application/json","role":role,
        "created_at":"2026-12-17T00:00:00Z",
        "parent_artifact_ids":parents or []
    })
    index["required_artifact_ids"].append(aid)
    index["required_roles"].append(role)


def build_interop_fixture(bundle:Path)->Path:
    bundle.mkdir(parents=True,exist_ok=True)
    index_path=build_base_fixture(bundle)
    index=json.loads(index_path.read_text(encoding="utf-8"))
    for sub in ("traces","profiles","receipts"):
        (bundle/"interop"/sub).mkdir(parents=True,exist_ok=True)
    for suffix in ("a","b"):
        trace_name=f"synthetic_{suffix}_telemetry.json"
        profile_name=f"synthetic_{suffix}_v0_1.json"
        trace_rel=f"interop/traces/{trace_name}"
        profile_rel=f"interop/profiles/{profile_name}"
        receipt_rel=f"interop/receipts/synthetic_{suffix}_normalized.json"
        trace_src=ROOT/"docs"/"research"/"pdom"/"interop"/"traces"/trace_name
        profile_src=ROOT/"docs"/"research"/"pdom"/"interop"/"profiles"/profile_name
        trace_bytes,profile_bytes=trace_src.read_bytes(),profile_src.read_bytes()
        (bundle/trace_rel).write_bytes(trace_bytes)
        (bundle/profile_rel).write_bytes(profile_bytes)
        receipt=normalize_trace_bytes(trace_bytes,profile_bytes)
        (bundle/receipt_rel).write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n",encoding="utf-8")
        tid,pid,rid=f"source-trace-{suffix}",f"adapter-profile-{suffix}",f"normalized-receipt-{suffix}"
        add(index,bundle,tid,"process_trace",trace_rel)
        add(index,bundle,pid,"adapter_profile",profile_rel)
        add(index,bundle,rid,"normalized_trace_receipt",receipt_rel,[tid,pid])
    index["required_artifact_ids"]=sorted(set(index["required_artifact_ids"]))
    index["required_roles"]=sorted(set(index["required_roles"]))
    index_path.write_text(json.dumps(index,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    return index_path


if __name__=="__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: pdom_build_interop_demo_bundle_v0_1.py OUTPUT_DIR")
    print(build_interop_fixture(Path(sys.argv[1])))
