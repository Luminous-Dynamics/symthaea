from __future__ import annotations
import copy,json,unittest
from pathlib import Path
from verify_profile_rollout import RolloutError,verify_rollout
from verify_three_agent_kcrv import canonical_digest
ROOT=Path(__file__).resolve().parents[1]
class ProfileRolloutTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.model=json.loads((ROOT/'fixtures'/'kcrv_three_agent_multi_observation_v0_1.json').read_text())
  cls.rollout=json.loads((ROOT/'fixtures'/'profile_rollout_known_answers_v0_1.json').read_text())
  cls.report=verify_rollout(cls.model,cls.rollout)
 def test_every_one_of_eight_installation_subsets_is_checked(self):
  self.assertEqual(self.report['installation_subset_count'],8); self.assertEqual(self.report['checked_subset_count'],8); self.assertEqual(self.report['search_status'],'COMPLETE')
 def test_current_fixture_is_rollout_closed(self): self.assertTrue(self.report['rollout_closed']); self.assertEqual(self.report['rollout_coverage'],1.0); self.assertEqual(self.report['unsafe_subset_count'],0)
 def test_fully_active_candidate_and_empty_active_fallback_are_safe(self):
  self.assertTrue(self.report['candidate_robust_viable']); self.assertTrue(self.report['fallback_robust_viable'])
  bymask={x['subset_mask']:x for x in self.report['subset_receipts']}
  self.assertEqual(bymask[0]['minimum_progress_units'],0); self.assertEqual(bymask[7]['minimum_progress_units'],2)
 def test_partial_subset_receipts_include_policy_digests(self):
  self.assertTrue(all(len(x['mixed_policy_sha256'])==64 for x in self.report['subset_receipts']))
 def test_safe_candidate_and_fallback_can_still_have_unsafe_mixed_rollout(self):
  changed=copy.deepcopy(self.model)
  row=next(x for x in changed['joint_outcomes'] if x['world_id']=='w000' and x['actions']=={'A':'repair','B':'hold','C':'hold'})
  row['outcomes'][0]['invariant_holds']=False
  changed_rollout=copy.deepcopy(self.rollout); changed_rollout['model_binding']['model_sha256']=canonical_digest(changed); changed_rollout.pop('expected',None)
  result=verify_rollout(changed,changed_rollout)
  self.assertTrue(result['candidate_robust_viable']); self.assertTrue(result['fallback_robust_viable'])
  self.assertFalse(result['rollout_closed']); self.assertGreater(result['unsafe_subset_count'],0)
  bad=next(x for x in result['subset_receipts'] if x['active_agents']==['A'] and not x['robust_viable'])
  self.assertEqual(bad['counterexample']['world_id'],'w000'); self.assertEqual(bad['counterexample']['actions'],{'A':'repair','B':'hold','C':'hold'})
 def test_digest_mismatch_is_rejected(self):
  changed=copy.deepcopy(self.rollout); changed['model_binding']['model_sha256']='0'*64
  with self.assertRaisesRegex(RolloutError,'model_digest_mismatch'): verify_rollout(self.model,changed)
 def test_candidate_profile_digest_mismatch_is_rejected(self):
  changed=copy.deepcopy(self.rollout); changed['candidate_profile']['policy_sha256']='0'*64
  with self.assertRaisesRegex(RolloutError,'candidate_profile_digest_mismatch'): verify_rollout(self.model,changed)
 def test_cap_exhaustion_returns_unknown_rollout(self):
  result=verify_rollout(self.model,self.rollout,candidate_cap=3)
  self.assertEqual(result['search_status'],'UNKNOWN_ROLLOUT'); self.assertIsNone(result['rollout_closed']); self.assertEqual(result['checked_subset_count'],3)
 def test_profile_version_is_required(self):
  changed=copy.deepcopy(self.rollout); changed['candidate_profile']['version']=''
  with self.assertRaisesRegex(RolloutError,'candidate_version_missing'): verify_rollout(self.model,changed)
if __name__=='__main__': unittest.main()
