from __future__ import annotations
import json
import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
PROJECT=ROOT/"docs"/"research"/"pdom"/"interop"
try:
    import jsonschema
except ImportError:
    jsonschema=None
sys.path.insert(0,str(ROOT/"interop"))
from pdom_trace_adapter_v0_2 import normalize_trace_bytes


@unittest.skipIf(jsonschema is None,"optional jsonschema dependency is not installed")
class TraceQualityV02SchemaTests(unittest.TestCase):
    def test_v02_schemas_are_valid(self):
        for name in ("pdom-trace-adapter-profile-v0.2.schema.json","pdom-normalized-trace-receipt-v0.2.schema.json"):
            schema=json.loads((PROJECT/name).read_text())
            jsonschema.Draft202012Validator.check_schema(schema)

    def test_profiles_validate(self):
        schema=json.loads((PROJECT/"pdom-trace-adapter-profile-v0.2.schema.json").read_text())
        validator=jsonschema.Draft202012Validator(schema)
        for path in sorted((PROJECT/"profiles").glob("*_v0_2.json")):
            self.assertEqual(list(validator.iter_errors(json.loads(path.read_text()))),[],str(path))

    def test_receipts_validate(self):
        schema=json.loads((PROJECT/"pdom-normalized-trace-receipt-v0.2.schema.json").read_text())
        validator=jsonschema.Draft202012Validator(schema)
        for suffix in ("a","b"):
            trace=(PROJECT/"traces"/f"synthetic_{suffix}_telemetry.json").read_bytes()
            profile=json.loads((PROJECT/"profiles"/f"synthetic_{suffix}_v0_2.json").read_text())
            profile["source_trace_ref"]=f"interop_v0_2/traces/synthetic_{suffix}_telemetry.json"
            profile_bytes=(json.dumps(profile,indent=2)+"\n").encode()
            receipt=normalize_trace_bytes(trace,profile_bytes)
            self.assertEqual(list(validator.iter_errors(receipt)),[],suffix)


if __name__=="__main__":
    unittest.main()
