from __future__ import annotations
import copy,json,unittest
from pathlib import Path
from verify_intermittent_coordination import ProtocolError,simulate_trace,verify_protocol
ROOT=Path(__file__).resolve().parents[1]
class IntermittentCoordinationTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.model=json.loads((ROOT/'fixtures'/'kcrv_three_agent_multi_observation_v0_1.json').read_text())
  cls.rollout=json.loads((ROOT/'fixtures'/'profile_rollout_known_answers_v0_1.json').read_text())
  cls.manifest=json.loads((ROOT/'fixtures'/'intermittent_coordination_protocol_v0_1.json').read_text())
  cls.reports={r['trace_id']:r for r in verify_protocol(cls.model,cls.rollout,cls.manifest)}
 def test_full_window_eventually_confirms_all_agents(self):
  r=self.reports['all_acknowledged_in_window']; self.assertEqual(r['status'],'COMPLETE'); self.assertTrue(r['fully_confirmed']); self.assertEqual(r['installed_agents'],['A','B','C']); self.assertEqual(r['acknowledged_agents'],['A','B','C'])
 def test_all_installed_but_all_acks_lost_is_not_confirmed(self):
  r=self.reports['all_installed_acknowledgements_lost']; self.assertEqual(r['installed_agents'],['A','B','C']); self.assertEqual(r['acknowledged_agents'],[]); self.assertFalse(r['fully_confirmed']); self.assertEqual(r['ack_lost_count'],3)
 def test_partial_installation_remains_safe_after_partition(self):
  r=self.reports['one_install_then_partition']; self.assertEqual(r['installed_agents'],['A']); self.assertFalse(r['link_up']); self.assertEqual(r['unsafe_transition_count'],0); self.assertEqual(r['minimum_progress_units'],1)
 def test_restart_reverts_one_agent_without_unsafe_mixed_mode(self):
  r=self.reports['restart_reverts_installed_agent']; self.assertEqual(r['installed_agents'],['A','C']); self.assertEqual(r['acknowledged_agents'],['A','C']); self.assertFalse(r['fully_confirmed']); self.assertEqual(r['unsafe_transition_count'],0)
 def test_stale_profile_ack_is_rejected_without_marking_agent_confirmed(self):
  r=self.reports['stale_ack_rejected']; self.assertEqual(r['status'],'REJECTED_EVENT'); self.assertEqual(r['rejection_reason'],'stale_or_mismatched_profile_ack'); self.assertEqual(r['acknowledged_agents'],[])
 def test_install_while_link_down_is_rejected(self):
  r=self.reports['install_while_link_down_rejected']; self.assertEqual(r['status'],'REJECTED_EVENT'); self.assertEqual(r['rejection_reason'],'install_requires_link_up')
 def test_ack_before_install_is_rejected(self):
  r=self.reports['ack_before_install_rejected']; self.assertEqual(r['status'],'REJECTED_EVENT'); self.assertEqual(r['rejection_reason'],'ack_for_not_installed_agent')
 def test_event_cap_returns_unknown_not_complete(self):
  trace=self.manifest['traces'][0]
  r=simulate_trace(self.model,self.rollout,trace,max_events=2)
  self.assertEqual(r['status'],'UNKNOWN_PROTOCOL'); self.assertFalse(r['fully_confirmed']); self.assertEqual(r['processed_event_count'],2)
 def test_unsupported_event_returns_unknown_protocol(self):
  trace={'id':'bad','events':[{'kind':'MAGIC_ACTIVATE'}]}
  r=simulate_trace(self.model,self.rollout,trace)
  self.assertEqual(r['status'],'UNKNOWN_PROTOCOL'); self.assertIsNotNone(r['rejection_reason'])
 def test_all_transition_receipts_are_robustly_viable(self):
  for report in self.reports.values():
   self.assertTrue(report['final_state_robust_viable'])
   self.assertTrue(all(x['robust_viable'] for x in report['transition_receipts']))
 def test_lost_ack_does_not_revert_actual_installation(self):
  r=self.reports['all_installed_acknowledgements_lost']
  self.assertEqual(set(r['installed_agents']),{'A','B','C'}); self.assertEqual(r['acknowledged_agents'],[])
 def test_policy_digest_mismatch_in_manifest_is_rejected(self):
  changed=copy.deepcopy(self.manifest); changed['candidate_sha256']='0'*64
  with self.assertRaisesRegex(ProtocolError,'manifest_candidate_digest_mismatch'):
   verify_protocol(self.model,self.rollout,changed)
 def test_duplicate_same_profile_install_preserves_received_ack(self):
  digest=self.manifest['candidate_sha256']
  trace={'id':'duplicate_install','events':[{'kind':'LINK_UP'},{'kind':'INSTALL','agent':'A','profile_sha256':digest},{'kind':'ACK_RECEIVED','agent':'A','profile_sha256':digest},{'kind':'INSTALL','agent':'A','profile_sha256':digest}]}
  r=simulate_trace(self.model,self.rollout,trace)
  self.assertEqual(r['status'],'COMPLETE'); self.assertEqual(r['installed_agents'],['A']); self.assertEqual(r['acknowledged_agents'],['A'])
if __name__=='__main__': unittest.main()
