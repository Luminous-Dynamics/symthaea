import unittest
from source_independence import aggregate_independent_evidence, compare_copy_inflation, legacy_observation_confidence

def obs(oid, root="root-a", stance="SUPPORT", source="source-a", seq=1, **extra):
    return {"observation_id":oid,"proposition_id":"claim-01","subject_id":"agent-b",
            "source_id":source,"lineage_root":root,"stance":stance,"sequence":seq,**extra}

class SourceIndependenceTests(unittest.TestCase):
    def aggregate(self, rows, as_of=10):
        return aggregate_independent_evidence(rows,proposition_id="claim-01",subject_id="agent-b",as_of_sequence=as_of)
    def test_twenty_copies_of_one_root_count_as_one_independent_root(self):
        rows=[obs(f"copy-{i}",root="root-original",source=f"reporter-{i}") for i in range(20)]
        report=self.aggregate(rows)
        self.assertEqual(report.independent_lineage_roots,1); self.assertEqual(report.status,"SUPPORTS")
        self.assertIsNone(report.calibrated_probability)
    def test_twenty_copies_inflate_legacy_confidence_to_cap(self):
        result=compare_copy_inflation(original_sources=1,copies_per_source=20)
        self.assertEqual(result["legacy_count_based_confidence"],0.95)
        self.assertEqual(result["independence_aware_evidence_roots"],1)
        self.assertIsNone(result["independence_aware_probability"])
    def test_distinct_roots_remain_distinct(self):
        report=self.aggregate([obs("a","root-a"),obs("b","root-b",source="s-b")])
        self.assertEqual(report.independent_lineage_roots,2)
    def test_independent_support_and_refutation_remain_conflict(self):
        report=self.aggregate([obs("a","root-a"),obs("b","root-b","REFUTE",source="s-b")])
        self.assertEqual(report.status,"CONFLICT")
    def test_conflicting_reports_from_one_root_are_source_inconsistency(self):
        report=self.aggregate([obs("a","root-a"),obs("b","root-a","REFUTE",source="mirror")])
        self.assertEqual(report.status,"CONFLICT"); self.assertEqual(report.within_root_conflict_roots,("root-a",))
    def test_missing_lineage_fails_closed(self):
        report=self.aggregate([obs("a",None)])
        self.assertEqual(report.status,"INDETERMINATE"); self.assertFalse(report.complete)
        self.assertIsNone(report.calibrated_probability)
    def test_stale_observations_are_excluded(self):
        report=self.aggregate([obs("old","root-old",valid_until_sequence=3)],as_of=4)
        self.assertEqual(report.status,"UNKNOWN"); self.assertEqual(report.observations_stale_or_future,1)
    def test_future_observations_are_excluded(self):
        report=self.aggregate([obs("future","root-future",seq=11)],as_of=10)
        self.assertEqual(report.status,"UNKNOWN"); self.assertEqual(report.observations_stale_or_future,1)
    def test_wrong_subject_does_not_contaminate_view(self):
        row=obs("other"); row["subject_id"]="agent-c"
        self.assertEqual(self.aggregate([row]).status,"UNKNOWN")
    def test_duplicate_observation_ids_rejected(self):
        row=obs("same")
        with self.assertRaisesRegex(ValueError,"duplicate observation_id"): self.aggregate([row,dict(row)])
    def test_unknown_fields_rejected(self):
        row=obs("a"); row["confidence"]=0.99
        with self.assertRaisesRegex(ValueError,"unknown observation fields"): self.aggregate([row])
    def test_boolean_sequence_rejected(self):
        row=obs("a"); row["sequence"]=True
        with self.assertRaisesRegex(ValueError,"sequence"): self.aggregate([row])
    def test_order_permutation_is_invariant(self):
        rows=[obs("a","root-a"),obs("b","root-b","REFUTE",source="s-b"),obs("c","root-a",source="copier")]
        self.assertEqual(self.aggregate(rows).to_dict(),self.aggregate(list(reversed(rows))).to_dict())
    def test_legacy_heuristic_reproduced(self):
        self.assertAlmostEqual(legacy_observation_confidence(1),0.15)
        self.assertAlmostEqual(legacy_observation_confidence(5),0.35)
        self.assertEqual(legacy_observation_confidence(100),0.95)
    def test_invalid_count_rejected(self):
        with self.assertRaisesRegex(ValueError,"observation_count"): legacy_observation_confidence(1.5)
    def test_empty_evidence_is_unknown_not_false(self):
        report=self.aggregate([]); self.assertEqual(report.status,"UNKNOWN")
        self.assertTrue(report.complete); self.assertIsNone(report.calibrated_probability)
if __name__=="__main__": unittest.main()
