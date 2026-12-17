from __future__ import annotations
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "change_impact"))
from pdom_change_impact_v0_1 import analyze_change_impact


def build_chain(n):
    evidence=[{"evidence_id":"e0","impact_domains":["source_domain"],"depends_on":[]}]
    for i in range(1,n):
        evidence.append({"evidence_id":f"e{i}","impact_domains":["other_domain"],"depends_on":[f"e{i-1}"]})
    model={"schema_version":"0.1","model_id":f"SYNTHETIC-LONG-CHAIN-{n}",
      "scope_registry":{"source.change":["source_domain"],"unrelated.change":["other_domain"]},
      "evidence":evidence,
      "claims":[{"claim_id":"final-claim","requires_evidence":[f"e{n-1}"],"sensitive_domains":["source_domain"]}]}
    change={"change_id":"SYNTHETIC-CHANGE","changed_paths":["source.change"]}
    return json.dumps(model,sort_keys=True).encode(),json.dumps(change,sort_keys=True).encode()


def statuses(result):
    return {x["claim_id"]:x["status"] for x in result.get("claims",[])}


class ChangeImpactScaleAndMetamorphicTests(unittest.TestCase):
    def test_5000_node_chain_invalidation_closure(self):
        model,change=build_chain(5000); result=analyze_change_impact(model,change)
        self.assertEqual(result["disposition"],"IMPACT_ANALYSIS_COMPLETE_NOT_REQUALIFIED")
        self.assertEqual(len(result["invalidated_evidence"]),5000)
        self.assertEqual(statuses(result)["final-claim"],"INVALIDATED_REQUALIFICATION_REQUIRED")

    def test_10000_node_chain_invalidation_closure(self):
        model,change=build_chain(10000); result=analyze_change_impact(model,change)
        self.assertEqual(result["disposition"],"IMPACT_ANALYSIS_COMPLETE_NOT_REQUALIFIED")
        self.assertEqual(len(result["invalidated_evidence"]),10000)
        self.assertEqual(statuses(result)["final-claim"],"INVALIDATED_REQUALIFICATION_REQUIRED")

    def test_impact_is_monotone_when_adding_a_changed_path(self):
        model={"schema_version":"0.1","model_id":"SYNTHETIC-MONOTONE",
          "scope_registry":{"change.a":["a"],"change.b":["b"]},
          "evidence":[{"evidence_id":"a0","impact_domains":["a"],"depends_on":[]},{"evidence_id":"b0","impact_domains":["b"],"depends_on":[]},{"evidence_id":"combined","impact_domains":["a","b"],"depends_on":["a0","b0"]}],
          "claims":[{"claim_id":"combined-claim","requires_evidence":["combined"],"sensitive_domains":["a","b"]}]}
        one={"change_id":"one","changed_paths":["change.a"]}; two={"change_id":"two","changed_paths":["change.a","change.b"]}
        r1=analyze_change_impact(json.dumps(model).encode(),json.dumps(one).encode())
        r2=analyze_change_impact(json.dumps(model).encode(),json.dumps(two).encode())
        self.assertTrue(set(r1["invalidated_evidence"]).issubset(set(r2["invalidated_evidence"])))
        self.assertEqual(r1["claims"][0]["status"],"INVALIDATED_REQUALIFICATION_REQUIRED")
        self.assertEqual(r2["claims"][0]["status"],"INVALIDATED_REQUALIFICATION_REQUIRED")

    def test_unrelated_change_does_not_shrink_existing_impact(self):
        model={"schema_version":"0.1","model_id":"SYNTHETIC-UNRELATED",
          "scope_registry":{"change.a":["a"],"change.b":["b"]},
          "evidence":[{"evidence_id":"a0","impact_domains":["a"],"depends_on":[]},{"evidence_id":"b0","impact_domains":["b"],"depends_on":[]}],
          "claims":[{"claim_id":"claim-a","requires_evidence":["a0"],"sensitive_domains":["a"]},{"claim_id":"claim-b","requires_evidence":["b0"],"sensitive_domains":["b"]}]}
        one={"change_id":"one","changed_paths":["change.a"]}; two={"change_id":"two","changed_paths":["change.a","change.b"]}
        r1=analyze_change_impact(json.dumps(model).encode(),json.dumps(one).encode())
        r2=analyze_change_impact(json.dumps(model).encode(),json.dumps(two).encode())
        self.assertTrue(set(r1["invalidated_evidence"]).issubset(set(r2["invalidated_evidence"])))
        self.assertEqual(statuses(r1)["claim-a"],"INVALIDATED_REQUALIFICATION_REQUIRED")
        self.assertEqual(statuses(r2)["claim-a"],"INVALIDATED_REQUALIFICATION_REQUIRED")
        self.assertEqual(statuses(r1)["claim-b"],"UNCHANGED_BY_DECLARED_CHANGE_NOT_REQUALIFIED")
        self.assertEqual(statuses(r2)["claim-b"],"INVALIDATED_REQUALIFICATION_REQUIRED")

    def test_dependency_transitive_closure_is_exact(self):
        model={"schema_version":"0.1","model_id":"SYNTHETIC-CLOSURE",
          "scope_registry":{"change.a":["a"],"change.b":["b"]},
          "evidence":[{"evidence_id":"root","impact_domains":["a"],"depends_on":[]},{"evidence_id":"child","impact_domains":["b"],"depends_on":["root"]},{"evidence_id":"grandchild","impact_domains":["b"],"depends_on":["child"]},{"evidence_id":"sibling","impact_domains":["b"],"depends_on":[]}],
          "claims":[{"claim_id":"claim","requires_evidence":["grandchild"],"sensitive_domains":["b"]}]}
        change={"change_id":"x","changed_paths":["change.a"]}
        result=analyze_change_impact(json.dumps(model).encode(),json.dumps(change).encode())
        self.assertEqual(result["invalidated_evidence"],["child","grandchild","root"])
        self.assertNotIn("sibling",result["invalidated_evidence"])


if __name__=="__main__":
    unittest.main()
