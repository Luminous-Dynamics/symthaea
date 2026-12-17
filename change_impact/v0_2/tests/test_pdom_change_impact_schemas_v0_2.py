from __future__ import annotations
import json
import sys
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
try:
    import jsonschema
except ImportError:
    jsonschema=None
FIX=Path(__file__).parent.parent/"fixtures"
SCHEMAS=Path(__file__).parent.parent/"schemas"

@unittest.skipIf(jsonschema is None,"install jsonschema to run schema tests")
class GovernedChangeImpactSchemaTests(unittest.TestCase):
    def test_schemas_pass_draft_2020_12_meta_validation(self):
        for path in sorted(SCHEMAS.glob("*.schema.json")):
            jsonschema.Draft202012Validator.check_schema(json.loads(path.read_text()))
    def test_governed_model_fixture_validates(self):
        schema=json.loads((SCHEMAS/"governed-model-v0.2.schema.json").read_text())
        data=json.loads((FIX/"governed_model.synthetic.json").read_text())
        self.assertEqual(list(jsonschema.Draft202012Validator(schema).iter_errors(data)),[])
    def test_approval_fixture_validates(self):
        schema=json.loads((SCHEMAS/"approval-record-v0.1.schema.json").read_text())
        data=json.loads((FIX/"approval_record.synthetic.json").read_text())
        self.assertEqual(list(jsonschema.Draft202012Validator(schema).iter_errors(data)),[])
    def test_change_event_fixture_validates(self):
        schema=json.loads((SCHEMAS/"change-event-v0.2.schema.json").read_text())
        data=json.loads((FIX/"change_event.synthetic.json").read_text())
        self.assertEqual(list(jsonschema.Draft202012Validator(schema).iter_errors(data)),[])
    def test_unknown_policy_cannot_be_relaxed_by_schema(self):
        schema=json.loads((SCHEMAS/"governed-model-v0.2.schema.json").read_text())
        data=json.loads((FIX/"governed_model.synthetic.json").read_text())
        data["coverage_declaration"]["unknown_change_policy"]="ignore"
        self.assertTrue(list(jsonschema.Draft202012Validator(schema).iter_errors(data)))

if __name__=="__main__":
    unittest.main()
