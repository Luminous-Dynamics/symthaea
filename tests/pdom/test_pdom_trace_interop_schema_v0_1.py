from __future__ import annotations
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
try:
    import jsonschema
except ImportError:
    jsonschema=None
sys.path.insert(0,str(ROOT/"tools"))
from pdom_build_interop_demo_bundle_v0_1 import build_interop_fixture

DATA=ROOT/"docs"/"research"/"pdom"/"interop"


@unittest.skipIf(jsonschema is None,"optional jsonschema dependency is not installed")
class PdomInteropSchemaTests(unittest.TestCase):
    def test_adapter_profiles_validate(self):
        schema=json.loads((DATA/"pdom-trace-adapter-profile-v0.1.schema.json").read_text())
        jsonschema.Draft202012Validator.check_schema(schema)
        validator=jsonschema.Draft202012Validator(schema)
        for path in sorted((DATA/"profiles").glob("*_v0_1.json")):
            instance=json.loads(path.read_text())
            self.assertEqual(list(validator.iter_errors(instance)),[],str(path))

    def test_normalized_receipts_validate(self):
        profile_schema=json.loads((DATA/"pdom-trace-adapter-profile-v0.1.schema.json").read_text())
        receipt_schema=json.loads((DATA/"pdom-normalized-trace-receipt-v0.1.schema.json").read_text())
        jsonschema.Draft202012Validator.check_schema(profile_schema)
        jsonschema.Draft202012Validator.check_schema(receipt_schema)
        for profile_path in sorted((DATA/"profiles").glob("*.json")):
            profile=json.loads(profile_path.read_text())
            trace_name="synthetic_a_telemetry.json" if "synthetic_a" in profile_path.name else "synthetic_b_telemetry.json"
            trace_path=DATA/"traces"/trace_name
            from pdom_trace_adapter_v0_1 import normalize_trace_bytes
            receipt=normalize_trace_bytes(trace_path.read_bytes(),profile_path.read_bytes())
            errors=list(jsonschema.Draft202012Validator(receipt_schema).iter_errors(receipt))
            self.assertEqual(errors,[],str(profile_path))

    def test_integrated_bundle_schema_validates(self):
        schema_path=ROOT/"docs"/"research"/"pdom"/"pdom-evidence-bundle-v0.1.schema.json"
        schema=json.loads(schema_path.read_text())
        jsonschema.Draft202012Validator.check_schema(schema)
        with tempfile.TemporaryDirectory() as temp:
            index_path=build_interop_fixture(Path(temp)/"bundle")
            instance=json.loads(index_path.read_text())
            errors=list(jsonschema.Draft202012Validator(schema).iter_errors(instance))
            self.assertEqual(errors,[])


if __name__=="__main__":
    unittest.main()
