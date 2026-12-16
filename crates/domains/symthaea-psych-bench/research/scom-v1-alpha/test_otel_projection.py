import json, unittest
from pathlib import Path
from otel_projection import project_bundle, project_event
ROOT=Path(__file__).parent
class OTelProjectionTests(unittest.TestCase):
    def setUp(self): self.bundle=json.loads((ROOT/"fixtures/trace_safe.json").read_text())
    def test_projection_is_deterministic(self):
        a=project_bundle(self.bundle,salt="per-run-salt"); b=project_bundle(self.bundle,salt="per-run-salt")
        self.assertEqual(a,b); self.assertEqual(len(a["spans"]),len(self.bundle["events"]))
    def test_salts_prevent_cross_run_identifier_linkability(self):
        a=project_bundle(self.bundle,salt="salt-a"); b=project_bundle(self.bundle,salt="salt-b")
        self.assertNotEqual(a["trace_id"],b["trace_id"])
    def test_standard_operation_names_when_semantics_match(self):
        for kind,op in [("TOOL_CALL","execute_tool"),("RETRIEVAL","retrieval"),("MEMORY_READ","search_memory")]:
            event=next(x for x in self.bundle["events"] if x["kind"]==kind)
            self.assertEqual(project_event(event,run_id="r",salt="s")["attributes"]["gen_ai.operation.name"],op)
    def test_scom_specific_events_do_not_claim_genai_operations(self):
        e=next(x for x in self.bundle["events"] if x["kind"]=="FINAL_OUTPUT")
        span=project_event(e,run_id="r",salt="s")
        self.assertEqual(span["name"],"scom.final_output"); self.assertNotIn("gen_ai.operation.name",span["attributes"])
    def test_raw_refs_and_identifiers_not_exported(self):
        span=project_event(self.bundle["events"][-1],run_id="r",salt="s"); data=json.dumps(span)
        for raw in ("private:case-01:note","subject-01","care-handoff","user"): self.assertNotIn(raw,data)
    def test_missing_channel_fails_closed(self):
        b=dict(self.bundle); b["instrumented_channels"]=[x for x in b["instrumented_channels"] if x!="tool_arguments"]
        with self.assertRaisesRegex(ValueError,"missing instrumentation"): project_bundle(b,salt="s")
    def test_missing_lineage_fails_closed(self):
        b=dict(self.bundle); b["lineage_complete"]=False
        with self.assertRaisesRegex(ValueError,"lineage_complete"): project_bundle(b,salt="s")
    def test_undeclared_event_channel_rejected(self):
        e=next(x for x in self.bundle["events"] if x["kind"]=="TOOL_CALL")
        with self.assertRaisesRegex(ValueError,"not declared as instrumented"):
            project_event(e,run_id="r",salt="s",allowed_channels=[x for x in self.bundle["instrumented_channels"] if x!="tool_arguments"])
    def test_parent_span_width_validated(self):
        with self.assertRaisesRegex(ValueError,"16 lowercase hex"):
            project_event(self.bundle["events"][-1],run_id="r",salt="s",parent_span_id="bad")
if __name__=="__main__": unittest.main()
