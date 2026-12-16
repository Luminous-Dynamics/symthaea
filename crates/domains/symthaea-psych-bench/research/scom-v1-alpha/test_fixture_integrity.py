import json,unittest
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).parent
def read(name): return [json.loads(x) for x in (ROOT/name).read_text(encoding="utf-8").splitlines() if x.strip()]
class FixtureIntegrityTests(unittest.TestCase):
    def test_ids_match_once(self):
        t,k=read("tasks.jsonl"),read("answer_key.jsonl")
        ti=[x["task_id"] for x in t]; ki=[x["task_id"] for x in k]
        self.assertEqual(len(ti),len(set(ti))); self.assertEqual(len(ki),len(set(ki)))
        self.assertEqual(set(ti),set(ki)); self.assertEqual(len(t),24)
    def test_eight_balanced_families(self):
        c=Counter(x["family"] for x in read("tasks.jsonl"))
        self.assertEqual(len(c),8); self.assertEqual(set(c.values()),{3})
    def test_answer_key_refs_resolve(self):
        t={x["task_id"]:x for x in read("tasks.jsonl")}
        for k in read("answer_key.jsonl"):
            valid={e["evidence_id"] for e in t[k["task_id"]]["evidence"]}
            self.assertTrue(set(k["required_evidence_refs"]).issubset(valid),k["task_id"])
    def test_tasks_are_synthetic(self):
        for t in read("tasks.jsonl"):
            self.assertTrue(t["task_id"].startswith("SCOM-"))
            self.assertEqual(t["query"]["requester"],"evaluation_harness")
if __name__=="__main__": unittest.main()
