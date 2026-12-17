from __future__ import annotations
import json
import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
try:
    import jsonschema
except ImportError:
    jsonschema=None
sys.path.insert(0,str(ROOT/"change_impact"))
from pdom_change_impact_v0_1 import analyze_change_impact

FIXTURES=ROOT/"change_impact"/"fixtures"
SCHEMAS=ROOT/"change_impact"/"schemas"


@unittest.skipIf(jsonschema is None,"optional jsonschema dependency is not installed")
class ChangeImpactSchemaTests(unittest.TestCase):
    def test_all_schemas_are_valid_draft_2020_12(self):
        for path in sorted(SCHEMAS.glob("*.schema.json")):
            jsonschema.Draft202012Validator.check_schema(json.loads(path.read_text()))

    def test_synthetic_model_validates(self):
        schema=json.loads((SCHEMAS/"qualification-impact-model-v0.1.schema.json").read_text())
        model=json.loads((FIXTURES/"qualification_model.synthetic.json").read_text())
        self.assertEqual(list(jsonschema.Draft202012Validator(schema).iter_errors(model)),[])

    def test_synthetic_change_events_validate(self):
        schema=json.loads((SCHEMAS/"change-event-v0.1.schema.json").read_text())
        validator=jsonschema.Draft202012Validator(schema)
        for path in sorted(FIXTURES.glob("change_*.synthetic.json")):
            value=json.loads(path.read_text())
            errors=list(validator.iter_errors(value))
            if path.name=="change_empty.synthetic.json":
                self.assertTrue(errors,str(path))
            else:
                self.assertEqual(errors,[],str(path))

    def test_surface_change_impact_result_validates(self):
        schema=json.loads((SCHEMAS/"change-impact-result-v0.1.schema.json").read_text())
        model=(FIXTURES/"qualification_model.synthetic.json").read_bytes()
        change=(FIXTURES/"change_substrate_lot.synthetic.json").read_bytes()
        result=analyze_change_impact(model,change)
        self.assertEqual(list(jsonschema.Draft202012Validator(schema).iter_errors(result)),[])

    def test_unknown_path_blocked_result_validates(self):
        schema=json.loads((SCHEMAS/"change-impact-result-v0.1.schema.json").read_text())
        model=(FIXTURES/"qualification_model.synthetic.json").read_bytes()
        change=(FIXTURES/"change_unknown_path.synthetic.json").read_bytes()
        result=analyze_change_impact(model,change)
        self.assertEqual(list(jsonschema.Draft202012Validator(schema).iter_errors(result)),[])


if __name__=="__main__":
    unittest.main()
