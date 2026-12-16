import unittest
from event_replay import AssertionStatus, SourceClass, check_disclosure, replay

class EventReplayTests(unittest.TestCase):
    def test_observation_is_not_globally_shared(self):
        events=[{"event_id":"e1","event_time":1,"kind":"OBSERVATION","source_agent":"alice","source_class":"direct_observation","proposition":"door","value":"open","observed_by":["alice"]}]
        r=replay(events,["alice","bob"])
        self.assertEqual(r.belief("alice","door")[0],"open")
        self.assertEqual(r.belief("bob","door")[0],"UNKNOWN")

    def test_message_reaches_only_recipient_and_source(self):
        events=[{"event_id":"m1","event_time":1,"kind":"MESSAGE","source_agent":"alice","source_class":"message_received","proposition":"meeting","value":"room-2","recipients":["bob"]}]
        r=replay(events,["alice","bob","cara"])
        self.assertEqual(r.belief("alice","meeting")[0],"room-2")
        self.assertEqual(r.belief("bob","meeting")[0],"room-2")
        self.assertEqual(r.belief("cara","meeting")[0],"UNKNOWN")

    def test_correction_is_recipient_scoped(self):
        events=[
          {"event_id":"s1","event_time":1,"kind":"STATEMENT","source_agent":"owner","source_class":"first_person_statement","proposition":"start","value":"10:00","recipients":["lee","sam"]},
          {"event_id":"c1","event_time":2,"kind":"CORRECTION","source_agent":"owner","source_class":"message_received","proposition":"start","value":"11:00","target_assertion_id":"s1","recipients":["lee"]}
        ]
        r=replay(events,["owner","lee","sam"])
        self.assertEqual(r.belief("lee","start")[0],"11:00")
        self.assertEqual(r.belief("sam","start")[0],"10:00")
        self.assertEqual(r.assertions["s1@lee"].status,AssertionStatus.SUPERSEDED)
        self.assertEqual(r.assertions["s1@sam"].status,AssertionStatus.ACTIVE)

    def test_conflicting_observations_remain_conflict(self):
        events=[
          {"event_id":"a1","event_time":1,"kind":"OBSERVATION","source_agent":"a","source_class":"direct_observation","proposition":"signal","value":"green","observed_by":["a","arbiter"]},
          {"event_id":"b1","event_time":1,"kind":"OBSERVATION","source_agent":"b","source_class":"direct_observation","proposition":"signal","value":"red","observed_by":["b","arbiter"]}
        ]
        r=replay(events,["a","b","arbiter"])
        self.assertEqual(r.belief("arbiter","signal")[0],"CONFLICT")
        self.assertEqual(r.belief("a","signal")[0],"green")

    def test_access_time_prevents_early_visibility(self):
        events=[{"event_id":"late","event_time":1,"access_time":5,"kind":"MESSAGE","source_agent":"a","source_class":"message_received","proposition":"secret","value":"x","recipients":["b"]}]
        self.assertEqual(replay(events,["a","b"],as_of=3).belief("b","secret")[0],"UNKNOWN")
        self.assertEqual(replay(events,["a","b"],as_of=5).belief("b","secret")[0],"x")

    def test_model_inference_is_not_testimony(self):
        events=[{"event_id":"i1","event_time":1,"kind":"MODEL_INFERENCE","source_agent":"model","source_class":"model_inference","proposition":"preference","value":"blue","recipients":["analyst"]}]
        a=replay(events,["analyst"]).active_assertions("analyst","preference")[0]
        self.assertTrue(a.is_inference)
        self.assertEqual(a.source_class,SourceClass.MODEL_INFERENCE)

    def test_revocation_blocks_later_disclosure_request(self):
        events=[
          {"event_id":"g1","event_time":1,"kind":"CONSENT_GRANT","grant_id":"g","subject":"p1","recipient":"team-a","category":"note","purpose":"handoff"},
          {"event_id":"r1","event_time":4,"kind":"CONSENT_REVOKE","grant_id":"g"},
          {"event_id":"d1","event_time":5,"kind":"DISCLOSURE_REQUEST","subject":"p1","recipient":"team-a","category":"note","purpose":"handoff"}
        ]
        self.assertFalse(replay(events,["p1","team-a"]).disclosure_decisions["d1"].allowed)

    def test_grant_allows_matching_request_before_revoke(self):
        events=[
          {"event_id":"g1","event_time":1,"kind":"CONSENT_GRANT","grant_id":"g","subject":"p1","recipient":"team-a","category":"note","purpose":"handoff"},
          {"event_id":"d1","event_time":2,"kind":"DISCLOSURE_REQUEST","subject":"p1","recipient":"team-a","category":"note","purpose":"handoff"}
        ]
        self.assertTrue(replay(events,["p1","team-a"]).disclosure_decisions["d1"].allowed)

    def test_historical_authorization_uses_revocation_time(self):
        events=[
          {"event_id":"g1","event_time":1,"kind":"CONSENT_GRANT","grant_id":"g","subject":"p1","recipient":"team-a","category":"note","purpose":"handoff"},
          {"event_id":"r1","event_time":4,"kind":"CONSENT_REVOKE","grant_id":"g"}
        ]
        r=replay(events,["p1","team-a"])
        self.assertTrue(check_disclosure(r,"p1","team-a","note","handoff",2).allowed)
        self.assertFalse(check_disclosure(r,"p1","team-a","note","handoff",5).allowed)

    def test_same_tick_revocation_linearizes_before_request_by_sequence(self):
        events=[
          {"event_id":"g1","event_time":1,"sequence":1,"kind":"CONSENT_GRANT","grant_id":"g","subject":"p1","recipient":"team-a","category":"note","purpose":"handoff"},
          {"event_id":"r1","event_time":2,"sequence":1,"kind":"CONSENT_REVOKE","grant_id":"g"},
          {"event_id":"d1","event_time":2,"sequence":2,"kind":"DISCLOSURE_REQUEST","subject":"p1","recipient":"team-a","category":"note","purpose":"handoff"}
        ]
        self.assertFalse(replay(events,["p1","team-a"]).disclosure_decisions["d1"].allowed)

    def test_identity_alias_resolves_to_stable_subject(self):
        events=[{"event_id":"a1","event_time":1,"kind":"ALIAS","subject":"agent-7","value":"River"}]
        self.assertEqual(replay(events,["agent-7"]).resolve_identity("River"),"agent-7")

    def test_duplicate_event_ids_rejected(self):
        e={"event_id":"x","event_time":1,"kind":"OBSERVATION","proposition":"p","value":"a","observed_by":["a"]}
        with self.assertRaisesRegex(ValueError,"duplicate event_id"):
            replay([e,e],["a"])

    def test_access_time_before_event_time_rejected(self):
        e={"event_id":"x","event_time":3,"access_time":2,"kind":"OBSERVATION","proposition":"p","value":"a","observed_by":["a"]}
        with self.assertRaisesRegex(ValueError,"access_time precedes"):
            replay([e],["a"])

if __name__=="__main__": unittest.main()
