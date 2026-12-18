from __future__ import annotations
import copy,json,unittest,itertools
from pathlib import Path
from verify_three_agent_kcrv import ModelError,minimum_safe_rectangle_cover,synthesize,verify_policy
FIXTURE=Path(__file__).resolve().parents[1]/'fixtures'/'kcrv_three_agent_multi_observation_v0_1.json'
class ThreeAgentKCRVTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.doc=json.loads(FIXTURE.read_text()); cls.report=synthesize(cls.doc)
 def test_all_64_local_profiles_exhaustively_examined(self):
  self.assertEqual(self.report['candidate_profile_count'],64); self.assertEqual(self.report['examined_profile_count'],64); self.assertEqual(self.report['search_status'],'COMPLETE')
 def test_exact_robust_profile_count_is_37(self): self.assertEqual(self.report['robust_viable_profile_count'],37); self.assertEqual(self.report['rejected_profile_count'],27)
 def test_independent_closed_form_profile_count_matches_enumerator(self):
  local_tables=list(itertools.product(['hold','repair'],repeat=2))
  expected=sum(1 for profile in itertools.product(local_tables,repeat=3) if any(table==('hold','hold') for table in profile))
  self.assertEqual(expected,4**3-3**3); self.assertEqual(expected,self.report['robust_viable_profile_count'])
 def test_three_agents_each_have_two_observation_classes(self): self.assertEqual(self.report['observation_classes_per_agent'],{'A':2,'B':2,'C':2})
 def test_same_local_observation_maps_to_same_action(self):
  bad={'policy_by_agent':{'A':{'w000':'hold'},'B':{'B0':'hold','B1':'hold'},'C':{'C0':'hold','C1':'hold'}}}
  with self.assertRaisesRegex(ModelError,'forbidden_policy_input:world_id:A'): verify_policy(self.doc,bad)
 def test_marginal_action_product_contains_unsafe_triple_repair(self):
  self.assertFalse(self.report['supported_marginal_product_is_safe']); self.assertEqual(self.report['unsafe_projected_joint_actions'],[{'A':'repair','B':'repair','C':'repair'}])
 def test_maximum_rectangle_has_four_joint_actions_and_three_ties(self):
  self.assertEqual(self.report['maximum_safe_rectangle_cardinality'],4); self.assertEqual(self.report['maximum_safe_rectangle_count'],3); self.assertAlmostEqual(self.report['maximum_safe_rectangle_coverage'],4/7)
 def test_hold_fallback_is_safe_but_not_live(self): self.assertTrue(self.report['fallback_robust_viable']); self.assertEqual(self.report['fallback_minimum_progress_units'],0)
 def test_active_decentralized_profile_can_make_two_units_of_progress(self): self.assertEqual(self.report['best_decentralized_minimum_progress_units'],2)
 def test_centralized_upper_bound_is_not_a_decentralized_policy(self):
  self.assertFalse(self.report['centralized_upper_bound']['is_decentralized_policy']); self.assertEqual(self.report['centralized_upper_bound_minimum_progress_units'],2)
 def test_policy_can_condition_on_each_agents_actual_local_observation(self):
  profile={'policy_by_agent':{'A':{'A0':'hold','A1':'repair'},'B':{'B0':'hold','B1':'hold'},'C':{'C0':'repair','C1':'repair'}}}
  result=verify_policy(self.doc,profile); self.assertTrue(result['robust_viable']); self.assertEqual(result['minimum_progress_units'],1)
 def test_action_debit_must_match_declared_per_action_cost(self):
  changed=copy.deepcopy(self.doc); row=next(x for x in changed['joint_outcomes'] if x['world_id']=='w000' and x['actions']=={'A':'repair','B':'hold','C':'hold'}); row['outcomes'][0]['resource_debit_units']=0; row['outcomes'][0]['terminal_reserve_units']=12
  with self.assertRaisesRegex(ModelError,'action_resource_debit_mismatch'): synthesize(changed)
 def test_every_nondeterministic_outcome_must_be_safe(self):
  changed=copy.deepcopy(self.doc); row=next(x for x in changed['joint_outcomes'] if x['world_id']=='w000' and x['actions']=={'A':'repair','B':'hold','C':'hold'})
  row['outcomes'].append({'id':'adverse_alt','invariant_holds':False,'resource_debit_units':2,'terminal_reserve_units':10,'service_progress_units':1,'failure_tag':'adverse'})
  profile={'policy_by_agent':{'A':{'A0':'repair','A1':'repair'},'B':{'B0':'hold','B1':'hold'},'C':{'C0':'hold','C1':'hold'}}}
  self.assertFalse(verify_policy(changed,profile)['robust_viable'])
 def test_candidate_cap_returns_unknown_not_no_policy(self):
  partial=synthesize(self.doc,candidate_cap=1); self.assertEqual(partial['search_status'],'UNKNOWN_CAP_EXHAUSTED'); self.assertFalse(partial['search_complete']); self.assertEqual(partial['examined_profile_count'],1); self.assertNotIn('robust_viable_profile_count',partial)
 def test_incomplete_joint_outcome_table_is_rejected(self):
  changed=copy.deepcopy(self.doc); changed['joint_outcomes'].pop()
  with self.assertRaisesRegex(ModelError,'joint_outcome_table_incomplete_or_extra'): synthesize(changed)
 def test_world_and_transition_row_permutation_preserves_search_result(self):
  changed=copy.deepcopy(self.doc); changed['worlds'].reverse(); changed['joint_outcomes'].reverse()
  from verify_three_agent_kcrv import synthesize
  report=synthesize(changed)
  self.assertEqual(report['robust_viable_profile_count'],self.report['robust_viable_profile_count'])
  self.assertEqual(report['rejected_profile_count'],self.report['rejected_profile_count'])
  self.assertEqual(report['best_decentralized_minimum_progress_units'],self.report['best_decentralized_minimum_progress_units'])
 def test_resource_receipt_mutation_is_rejected(self):
  changed=copy.deepcopy(self.doc); changed['joint_outcomes'][0]['outcomes'][0]['terminal_reserve_units']=99
  with self.assertRaisesRegex(ModelError,'resource_receipt_mismatch'): synthesize(changed)
 def test_minimum_rectangle_cover_uses_three_modes_and_has_25_optima(self):
  self.assertEqual(self.report['minimum_safe_rectangle_cover_count'],3)
  self.assertEqual(self.report['minimum_safe_rectangle_cover_solution_count'],25)
  self.assertEqual(self.report['minimum_safe_rectangle_cover_safe_rectangle_count'],19)
  self.assertEqual(self.report['minimum_safe_rectangle_cover_candidate_count'],27)
  self.assertEqual(self.report['minimum_safe_rectangle_cover_coverage'],1.0)
 def test_every_minimum_cover_covers_all_safe_joint_actions_without_unsafe_vectors(self):
  safe={tuple(row[a] for a in ['A','B','C']) for row in self.report['safe_joint_actions']}
  self.assertEqual(len(self.report['minimum_safe_rectangle_cover']),25)
  for cover in self.report['minimum_safe_rectangle_cover']:
   covered=set()
   for rectangle in cover:
    vectors={tuple(row[a] for a in ['A','B','C']) for row in rectangle['joint_actions']}
    self.assertTrue(vectors<=safe)
    covered|=vectors
   self.assertEqual(covered,safe)
 def test_rectangle_cover_cap_returns_unknown_not_incomplete_cover(self):
  supported=self.report['supported_actions_by_agent']
  safe={tuple(row[a] for a in ['A','B','C']) for row in self.report['safe_joint_actions']}
  partial=minimum_safe_rectangle_cover(['A','B','C'],supported,safe,candidate_cap=1)
  self.assertEqual(partial['status'],'UNKNOWN_RECTANGLE_COVER')
  self.assertFalse(partial['complete'])
  self.assertIsNone(partial['minimum_cover_count'])
 def test_empty_safe_relation_has_zero_rectangle_cover(self):
  empty=minimum_safe_rectangle_cover(['A','B','C'],{'A':['hold'],'B':['hold'],'C':['hold']},set())
  self.assertTrue(empty['complete'])
  self.assertEqual(empty['minimum_cover_count'],0)
  self.assertEqual(empty['covers'],[[]])
if __name__=='__main__': unittest.main()
