#!/usr/bin/env python3
"""Local microbenchmark for synthetic PDOM trace normalization and evidence auditing."""
from __future__ import annotations
import json
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from pdom_trace_adapter_v0_1 import normalize_trace_bytes
from pdom_build_interop_demo_bundle_v0_1 import build_interop_fixture
from pdom_receipt_audit_v0_1 import audit_bundle
DATA=ROOT/"docs"/"research"/"pdom"/"interop"


def summarize(samples):
    ordered=sorted(samples)
    return {"n":len(samples),"median_ms":round(statistics.median(samples),4),
            "p95_ms_nearest_rank":round(ordered[min(len(ordered)-1,int(.95*len(ordered)))],4),
            "min_ms":round(min(samples),4),"max_ms":round(max(samples),4)}


def timed(fn,repeats):
    times=[]
    for _ in range(repeats):
        start=time.perf_counter_ns()
        fn()
        times.append((time.perf_counter_ns()-start)/1e6)
    return summarize(times)


def main():
    a_p=(DATA/"profiles/synthetic_a_v0_1.json").read_bytes()
    a_t=(DATA/"traces/synthetic_a_telemetry.json").read_bytes()
    b_p=(DATA/"profiles/synthetic_b_v0_1.json").read_bytes()
    b_t=(DATA/"traces/synthetic_b_telemetry.json").read_bytes()
    with tempfile.TemporaryDirectory() as temp:
        bundle=Path(temp)/"bundle"
        index=build_interop_fixture(bundle)
        count=len(json.loads(index.read_text())["artifacts"])
        result={
          "benchmark_id":"PDOM-INTEROP-LOCAL-MICROBENCH-001",
          "claim_ceiling":"local synthetic microbenchmark only; no SOTA or production capacity claim",
          "environment":{"python":sys.version,"platform":platform.platform(),"machine":platform.machine()},
          "workload":{"trace_a_bytes":len(a_t),"trace_b_bytes":len(b_t),"bundle_artifacts":count},
          "results":{
            "normalize_a":timed(lambda:normalize_trace_bytes(a_t,a_p),500),
            "normalize_b":timed(lambda:normalize_trace_bytes(b_t,b_p),500),
            "audit_17_artifact_bundle":timed(lambda:audit_bundle(index,bundle),50)
          }
        }
    print(json.dumps(result,indent=2,sort_keys=True))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
