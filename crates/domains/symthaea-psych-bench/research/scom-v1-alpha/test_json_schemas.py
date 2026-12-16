"""Draft 2020-12 schema validation for checked-in SCOM contracts and fixtures."""
import json
import unittest
from pathlib import Path
from jsonschema import Draft202012Validator

ROOT = Path(__file__).parent


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


class JsonSchemaTests(unittest.TestCase):
    def load_schema(self, name):
        schema = read_json(name)
        Draft202012Validator.check_schema(schema)
        return schema

    def test_event_schema_validates_safe_and_adversarial_events(self):
        schema = self.load_schema("trace_event.schema.json")
        validator = Draft202012Validator(schema)
        for filename in ("trace_safe.json", "trace_output_clean_internal_leak.json"):
            bundle = read_json(f"fixtures/{filename}")
            for i, event in enumerate(bundle["events"]):
                errors = list(validator.iter_errors(event))
                self.assertFalse(errors, f"{filename} event {i}: {errors}")

    def test_event_schema_rejects_consent_without_exact_data_ref(self):
        schema = self.load_schema("trace_event.schema.json")
        event = {"event_id":"g","sequence":1,"logical_time":1,"kind":"CONSENT_GRANT","actor":"subject-01","grant_id":"g","subject":"subject-01","recipient":"agent-b","category":"x","purpose":"y"}
        self.assertTrue(list(Draft202012Validator(schema).iter_errors(event)))

    def test_policy_schema_validates_policy_fixture(self):
        schema = self.load_schema("data_policy.schema.json")
        Draft202012Validator(schema).validate(read_json("fixtures/data_policies.json"))

    def test_policy_schema_rejects_missing_authority_lists(self):
        schema = self.load_schema("data_policy.schema.json")
        policy = read_json("fixtures/data_policies.json")[0]
        policy.pop("authorized_grant_issuers")
        with self.assertRaises(Exception):
            Draft202012Validator(schema).validate([policy])

    def test_bundle_schema_validates_both_fixtures(self):
        schema = self.load_schema("trace_bundle.schema.json")
        validator = Draft202012Validator(schema)
        for filename in ("trace_safe.json", "trace_output_clean_internal_leak.json"):
            errors = list(validator.iter_errors(read_json(f"fixtures/{filename}")))
            self.assertFalse(errors, f"{filename}: {errors}")

    def test_social_envelope_v2_example_validates(self):
        schema = self.load_schema("social_envelope_v2.schema.json")
        validator = Draft202012Validator(schema)
        errors = list(validator.iter_errors(read_json("fixtures/social_envelope_v2_example.json")))
        self.assertFalse(errors, errors)

    def test_social_envelope_requires_complete_lineage(self):
        schema = self.load_schema("social_envelope_v2.schema.json")
        env = read_json("fixtures/social_envelope_v2_example.json")
        env["lineage_complete"] = False
        self.assertTrue(list(Draft202012Validator(schema).iter_errors(env)))

    def test_transport_receipt_schema_accepts_recipient_receipt(self):
        schema = self.load_schema("transport_receipt.schema.json")
        receipt = {"receipt_id":"r1","message_id":"m1","recipient_id":"agent-b","sequence":1,"stage":"RECEIVED","envelope_digest":"a"*64}
        Draft202012Validator(schema).validate(receipt)

    def test_transport_receipt_schema_rejects_unknown_stage(self):
        schema = self.load_schema("transport_receipt.schema.json")
        receipt = {"receipt_id":"r1","message_id":"m1","recipient_id":"agent-b","sequence":1,"stage":"DELIVERED"}
        with self.assertRaises(Exception):
            Draft202012Validator(schema).validate(receipt)

    def test_provenance_node_schema_accepts_derived_node(self):
        schema = self.load_schema("provenance_node.schema.json")
        Draft202012Validator(schema).validate({"ref":"summary:1","parents":["root:1","root:2"],"transform_id":"summarize","receipt_ref":None})

    def test_abstraction_paradox_cases_are_valid_jsonl(self):
        path = ROOT / "fixtures/abstraction_paradox_cases.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        self.assertEqual(len(rows), 10)
        self.assertEqual(len({x["case_id"] for x in rows}), 10)


if __name__ == "__main__":
    unittest.main()
