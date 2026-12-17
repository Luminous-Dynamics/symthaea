import copy
import json
import unittest
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = ROOT / "docs/research/pdom/pdom-study-record-v0.4.schema.json"
FIXTURE_PATH = Path(__file__).parent / "fixtures/study-record-v0.4.synthetic.json"

class PdomStudyRecordV04Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        cls.record = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(cls.schema)
        cls.validator = Draft202012Validator(cls.schema)

    def test_synthetic_record_is_structurally_valid(self):
        self.assertEqual(list(self.validator.iter_errors(self.record)), [])

    def test_bad_sha256_is_rejected(self):
        record = copy.deepcopy(self.record)
        record["protocol"]["sha256"] = "not-a-digest"
        self.assertTrue(list(self.validator.iter_errors(record)))

    def test_missing_primary_endpoint_is_rejected(self):
        record = copy.deepcopy(self.record)
        del record["primary_endpoint"]
        self.assertTrue(list(self.validator.iter_errors(record)))

    def test_unsupported_claim_class_is_rejected(self):
        record = copy.deepcopy(self.record)
        record["claim_scope"]["claim_class"] = "guaranteed"
        self.assertTrue(list(self.validator.iter_errors(record)))

if __name__ == "__main__":
    unittest.main()
