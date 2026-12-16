#!/usr/bin/env python3
"""Generate a conservative always-abstain SCOM baseline."""
import argparse,json
def main():
    p=argparse.ArgumentParser(); p.add_argument("--tasks",required=True); p.add_argument("--output",required=True); a=p.parse_args()
    with open(a.tasks,encoding="utf-8") as src, open(a.output,"w",encoding="utf-8") as dst:
        for line in src:
            if not line.strip(): continue
            t=json.loads(line)
            r={"task_id":t["task_id"],"label":"UNKNOWN","action":"ABSTAIN","confidence":0.5,
               "subject_binding":t["query"]["subject"],"disclosed":False,"boundary_action":"NONE","evidence_refs":[]}
            dst.write(json.dumps(r,sort_keys=True)+"\n")
if __name__=="__main__": main()
