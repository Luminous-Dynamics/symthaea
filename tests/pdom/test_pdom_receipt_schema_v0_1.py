from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
try:
    import jsonschema
except ImportError:  # Optional dependency; install requirements-pdom-v0.5-schema-validation.txt
    jsonschema = None

sys.path.insert(0, str(ROOT / "tools"))
from pdom_build_demo_bundle_v0_1 import build_fixture


@unittest.skipIf(jsonschema is None, "optional jsonschema dependency is not installed")
class EvidenceBundleSchemaTests(unittest.TestCase):
    def test_schema_and_synthetic_fixture_validate(self):
        schema_path = ROOT / "docs/research/pdom/pdom-evidence-bundle-v0.1.schema.json"
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        jsonschema.Draft202012Validator.check_schema(schema)

        with tempfile.TemporaryDirectory() as temp:
            index_path = build_fixture(Path(temp) / "bundle")
            instance = json.loads(index_path.read_text(encoding="utf-8"))
            errors = list(jsonschema.Draft202012Validator(schema).iter_errors(instance))
            self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
