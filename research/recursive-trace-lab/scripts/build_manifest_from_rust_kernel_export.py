#!/usr/bin/env python3
"""Convert a Rust binary64 kernel export into the exact-rational RTL manifest."""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, math, struct
from fractions import Fraction as F
from pathlib import Path

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("rtl_reach",HERE/"verify_reachable_source_manifest.py")
reach=importlib.util.module_from_spec(spec); spec.loader.exec_module(reach)
FORMAT="rtl.rust_kernel_export.v1"
TOLERANCE=1e-10

class ExportError(ValueError): pass
def need(ok,msg):
    if not ok: raise ExportError(msg)
def canonical(obj): return json.dumps(obj,sort_keys=True,separators=(",",":")).encode()

def convert(obj):
    need(obj.get("format")==FORMAT,"unsupported Rust kernel export format")
    need(obj.get("probability_encoding")=="f64_shortest_roundtrip_decimal",
         "unsupported probability encoding")
    states=obj.get("state_ids"); indices=obj.get("initial_state_indices"); rows=obj.get("rows")
    need(isinstance(states,list) and states and all(isinstance(s,str) and s for s in states),
         "state_ids must be non-empty strings")
    need(len(states)==len(set(states)),"duplicate state IDs")
    need(isinstance(indices,list) and indices,"initial-state index set must be non-empty")
    need(all(isinstance(i,int) and not isinstance(i,bool) for i in indices),"initial indices must be integers")
    need(len(indices)==len(set(indices)),"duplicate initial-state index")
    need(all(0<=i<len(states) for i in indices),"initial-state index out of bounds")
    provenance=obj.get("provenance")
    need(isinstance(provenance,dict),"controller/schema/clock provenance is required")
    for field in ("controller_id","controller_digest","controller_semantics","state_schema",
                  "clock_id","clock_unit","clock_origin","environment_id","environment_digest",
                  "data_epoch","calibration_data_digest"):
        need(isinstance(provenance.get(field),str) and provenance[field].strip(),
             f"missing or empty provenance field: {field}")
    for field in ("controller_digest","environment_digest","calibration_data_digest"):
        digest=provenance[field]
        need(isinstance(digest,str) and len(digest)==64 and all(c in "0123456789abcdef" for c in digest),
             f"{field} must be a 64-character lowercase SHA-256 hex string")
    target_ids=provenance.get("target_state_ids")
    need(isinstance(target_ids,list) and target_ids,"target_state_ids must be non-empty")
    need(all(isinstance(x,str) and x in states for x in target_ids),
         "target_state_ids must refer to declared kernel states")
    need(len(target_ids)==len(set(target_ids)),"duplicate target state ID")
    target_ids=sorted(target_ids)
    need(isinstance(rows,list) and len(rows)==len(states),"one transition row is required for every state")
    normalized_rows=[]; diagnostics=[]; seen_sources=set()
    for row_index,row in enumerate(rows):
        need(isinstance(row,dict),"row must be an object")
        source=row.get("source_state")
        need(source==states[row_index],"rows must follow the declared state order")
        need(source not in seen_sources,"duplicate source row")
        seen_sources.add(source)
        transitions=row.get("transitions")
        need(isinstance(transitions,list) and len(transitions)==len(states),
             f"{source}: dense exporter must emit one entry per state")
        raw={}; seen_targets=set()
        for entry in transitions:
            need(isinstance(entry,dict),"transition must be an object")
            dst=entry.get("next_state"); decimal=entry.get("probability_decimal"); bits=entry.get("f64_bits")
            need(dst in states and dst not in seen_targets,f"{source}: unknown or duplicate next_state")
            seen_targets.add(dst)
            need(isinstance(decimal,str) and isinstance(bits,str) and bits.startswith("0x") and len(bits)==18,
                 f"{source}->{dst}: decimal and 64-bit binding required")
            try: f=float(decimal)
            except (ValueError,OverflowError,ZeroDivisionError) as exc:
                raise ExportError(f"{source}->{dst}: invalid decimal probability") from exc
            need(math.isfinite(f) and 0.0<=f<=1.0,f"{source}->{dst}: probability outside [0,1]")
            need(struct.pack(">d",f).hex()==bits[2:].lower(),
                 f"{source}->{dst}: decimal does not round-trip to declared f64 bits")
            raw[dst]=F.from_float(f)
        need(seen_targets==set(states),f"{source}: transition row does not cover all states")
        total=sum(raw.values(),F(0))
        need(total>0 and abs(float(total-1))<=TOLERANCE,f"{source}: raw exact-binary64 row sum outside Markov tolerance")
        norm={dst:raw[dst]/total for dst in states}
        correction=sum((abs(raw[dst]-norm[dst]) for dst in states),F(0))/2
        diagnostics.append({"source_state":source,"raw_binary64_exact_row_sum":str(total),
          "half_l1_renormalization_delta":str(correction),
          "normalization_delta_is_tv":False})
        normalized_rows.append({"source_state":source,"transitions":[
            {"next_state":dst,"probability":str(norm[dst])} for dst in states]})

    initial=[states[i] for i in sorted(indices)]
    manifest={"version":reach.VERSION,"state_ids":states,"initial_state_ids":initial,"rows":normalized_rows}
    kh=reach.kernel_digest(states,initial,normalized_rows)
    closure=set(initial); adjacency={r["source_state"]:[e["next_state"] for e in r["transitions"] if F(e["probability"])>0] for r in normalized_rows}
    frontier=list(initial)
    while frontier:
        source=frontier.pop()
        for dst in adjacency[source]:
            if dst not in closure: closure.add(dst); frontier.append(dst)
    reachable=sorted(closure); sh=reach.scope_digest(reachable)
    raw_manifest=canonical(manifest); manifest_sha=hashlib.sha256(raw_manifest).hexdigest()
    checked=reach.verify(manifest,raw_manifest,manifest_sha,kh,sh,declared=reachable)
    target_set_digest=hashlib.sha256(
      b"rtl-target-set-v1\n"+canonical(target_ids)).hexdigest()
    provenance_record={**provenance,"target_state_ids":target_ids,
      "target_set_digest":target_set_digest,"model_digest":kh}
    report={"status":"PASS","export_format":FORMAT,
      "raw_export_sha256_note":"computed by caller from original input bytes",
      "canonical_manifest_sha256":manifest_sha,"kernel_digest":kh,"source_scope_digest":sh,
      "reachable_state_ids":reachable,"unreachable_state_ids":checked["unreachable_state_ids"],
      "transition_rows":len(states),"normalization_diagnostics":diagnostics,
      "normalization_semantics":"each bit-bound shortest-roundtrip decimal is decoded to the exact binary64 rational, then the row is divided by its exact rational sum",
      "controller_provenance":provenance_record,
      "warning":"This manifest describes the exact rationally normalized binary64 values; it is not a claim that the raw binary64 entries sum to exactly one as real numbers."}
    bundle_kernel={"manifest":manifest,"expected_sha256":manifest_sha,
      "expected_kernel_digest":kh,"expected_source_scope_digest":sh,"declared_source_ids":reachable,
      "provenance":provenance_record}
    return manifest,report,bundle_kernel

def sample_export():
    return {"format":FORMAT,"probability_encoding":"f64_shortest_roundtrip_decimal",
      "state_ids":["start","middle","goal","never"],
      "initial_state_indices":[0],
      "provenance":{"controller_id":"demo-controller","controller_digest":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "controller_semantics":"state_conditioned_memoryless_policy","state_schema":"DemoWorldState.v1",
        "clock_id":"demo-clock-v1","clock_unit":"tick","clock_origin":"episode_start_monotonic",
        "environment_id":"sim-world-layout-01",
        "environment_digest":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
        "data_epoch":"calibration-epoch-2026-12-18-a",
        "calibration_data_digest":"dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd",
        "target_state_ids":["goal"]},
      "rows":[
       {"source_state":"start","transitions":[
        {"next_state":"start","probability_decimal":"0.1","f64_bits":"0x3fb999999999999a"},
        {"next_state":"middle","probability_decimal":"0.2","f64_bits":"0x3fc999999999999a"},
        {"next_state":"goal","probability_decimal":"0.7","f64_bits":"0x3fe6666666666666"},
        {"next_state":"never","probability_decimal":"0","f64_bits":"0x0000000000000000"}]},
       {"source_state":"middle","transitions":[
        {"next_state":"start","probability_decimal":"0","f64_bits":"0x0000000000000000"},
        {"next_state":"middle","probability_decimal":"0.3333333333333333","f64_bits":"0x3fd5555555555555"},
        {"next_state":"goal","probability_decimal":"0.6666666666666666","f64_bits":"0x3fe5555555555555"},
        {"next_state":"never","probability_decimal":"0","f64_bits":"0x0000000000000000"}]},
       {"source_state":"goal","transitions":[
        {"next_state":"start","probability_decimal":"0","f64_bits":"0x0000000000000000"},
        {"next_state":"middle","probability_decimal":"0","f64_bits":"0x0000000000000000"},
        {"next_state":"goal","probability_decimal":"1","f64_bits":"0x3ff0000000000000"},
        {"next_state":"never","probability_decimal":"0","f64_bits":"0x0000000000000000"}]},
       {"source_state":"never","transitions":[
        {"next_state":"start","probability_decimal":"0","f64_bits":"0x0000000000000000"},
        {"next_state":"middle","probability_decimal":"0","f64_bits":"0x0000000000000000"},
        {"next_state":"goal","probability_decimal":"0","f64_bits":"0x0000000000000000"},
        {"next_state":"never","probability_decimal":"1","f64_bits":"0x3ff0000000000000"}]}]}

def self_test():
    manifest,report,bundle=convert(sample_export())
    need(report["reachable_state_ids"]==["goal","middle","start"],"unexpected positive-support reachability")
    delta=next(x["half_l1_renormalization_delta"] for x in report["normalization_diagnostics"] if x["source_state"]=="middle")
    need(F(delta)>0,"expected a small non-zero rationalization normalization delta")
    need(bundle["expected_source_scope_digest"]==report["source_scope_digest"],"bundle scope mismatch")
    print("PASS Rust-export decimal/f64-bit binding and exact-rational manifest conversion")
    print("PASS normalized rational rows verified by independent reachability checker")
    print("PASS reachable start/middle/goal; zero-probability never edge excluded")
    tests=[
      ("wrong-format",lambda x:x.update(format="bad"),"unsupported Rust kernel export"),
      ("duplicate-state",lambda x:x["state_ids"].append("start"),"duplicate state IDs"),
      ("missing-initial",lambda x:x.update(initial_state_indices=[]),"initial-state index set"),
      ("index-oob",lambda x:x.update(initial_state_indices=[99]),"out of bounds"),
      ("decimal-bit-mismatch",lambda x:x["rows"][0]["transitions"][0].update(f64_bits="0x0000000000000000"),"does not round-trip"),
      ("negative-probability",lambda x:x["rows"][0]["transitions"][0].update(probability_decimal="-0.1"),"outside [0,1]"),
      ("missing-row",lambda x:x["rows"].pop(),"one transition row"),
      ("duplicate-target",lambda x:x["rows"][0]["transitions"][1].update(next_state="start"),"unknown or duplicate"),
      ("row-not-stochastic",lambda x:x["rows"][0]["transitions"][0].update(probability_decimal="0.3",f64_bits="0x3fd3333333333333"),"outside Markov tolerance"),
      ("missing-controller",lambda x:x["provenance"].pop("controller_id"),"controller_id"),
      ("bad-controller-digest",lambda x:x["provenance"].update(controller_digest="abc"),"64-character"),
      ("unknown-target",lambda x:x["provenance"].update(target_state_ids=["ghost"]),"refer to declared"),
      ("duplicate-target",lambda x:x["provenance"].update(target_state_ids=["goal","goal"]),"duplicate target"),
      ("missing-clock",lambda x:x["provenance"].update(clock_id=""),"clock_id"),
      ("missing-environment",lambda x:x["provenance"].pop("environment_id"),"environment_id"),
      ("bad-environment-digest",lambda x:x["provenance"].update(environment_digest="bad"),"environment_digest"),
      ("missing-data-epoch",lambda x:x["provenance"].update(data_epoch=""),"data_epoch"),
      ("bad-calibration-digest",lambda x:x["provenance"].update(calibration_data_digest="bad"),"calibration_data_digest")]
    for name,mutate,fragment in tests:
        obj=json.loads(json.dumps(sample_export())); mutate(obj)
        try: convert(obj)
        except ExportError as exc: need(fragment in str(exc),f"{name}: wrong rejection {exc}")
        else: raise AssertionError(f"accepted invalid Rust export: {name}")
        print("PASS reject "+name)
    print(f"PASS {len(tests)} negative controls")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path); parser.add_argument("--output-manifest",type=Path)
    parser.add_argument("--output-report",type=Path); parser.add_argument("--output-bundle-kernel",type=Path)
    args=parser.parse_args()
    if args.input is None: self_test(); return
    raw=args.input.read_bytes(); export=json.loads(raw); manifest,report,bundle=convert(export)
    report["raw_export_sha256"]=hashlib.sha256(raw).hexdigest()
    outputs=[(args.output_manifest,manifest),(args.output_report,report),(args.output_bundle_kernel,bundle)]
    for path,value in outputs:
        if path: path.write_text(json.dumps(value,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2,sort_keys=True))
if __name__=="__main__": main()
