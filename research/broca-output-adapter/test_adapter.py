import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from adapt_broca_report import build_dataset, load_jsonl, sha256_text


def frame(entity="alice", polarity="positive"):
    return {
        "predicate": "help",
        "arguments": {"AGENT": entity, "PATIENT": "bob"},
        "polarity": polarity,
        "modality": "actual",
        "epistemic": "asserted",
        "temporal": {"relation": "during", "interval_ref": "t-1"},
        "causal_relation": None,
        "evidence_refs": ["obs-1"],
    }


def make_inputs():
    text = "I am thinking about something."
    report = {
        "suite_id": "BROCA-ADAPTER-SYNTH-001",
        "cases": [{
            "case_id": "case-1",
            "target_text": "gold language target",
            "structured": {
                "readout": {
                    "decoder": "structured",
                    "intent": "reflect",
                    "surface": "AGENT:I ACTION:THINK PATIENT:SOMETHING",
                    "roles": [
                        {"role": "AGENT", "prime": "I"},
                        {"role": "ACTION", "prime": "THINK"},
                        {"role": "PATIENT", "prime": "SOMETHING"},
                    ],
                    "confidence": 0.71,
                },
                "translation": {
                    "translator": "structured-prose-v1",
                    "evidence_level": "deterministic",
                    "text": text,
                },
            },
        }],
    }
    gold = {"case-1": {"case_id": "case-1", "source_group_id": "source-1", "gold_frame": frame()}}
    parsed = {"case-1": {
        "case_id": "case-1",
        "source_text_sha256": sha256_text(text),
        "parser": {"name": "fixture-parser", "version": "0.1"},
        "semantic_frame": frame(),
    }}
    return report, gold, parsed


class AdapterTests(unittest.TestCase):
    def test_converts_exactly_matched_outputs_into_scorer_schema(self):
        report, gold, parsed = make_inputs()
        out = build_dataset(report, gold, parsed)
        self.assertEqual(out["case_count"], 1)
        self.assertEqual(out["cases"][0]["prediction"], frame())
        self.assertEqual(out["cases"][0]["source_group_id"], "source-1")

    def test_preserves_structured_prime_roles_without_entity_inference(self):
        report, gold, parsed = make_inputs()
        out = build_dataset(report, gold, parsed)
        metadata = out["cases"][0]["broca_metadata"]
        self.assertEqual(metadata["readout_roles"][0], {"role": "AGENT", "prime": "I"})
        self.assertEqual(out["cases"][0]["prediction"]["arguments"]["AGENT"], "alice")
        self.assertNotEqual(metadata["readout_roles"][0]["prime"], "alice")

    def test_rejects_sidecar_for_different_generated_text(self):
        report, gold, parsed = make_inputs()
        parsed["case-1"]["source_text_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "does not match exact generated text"):
            build_dataset(report, gold, parsed)

    def test_rejects_missing_proposition_instead_of_guessing_from_primes(self):
        report, gold, parsed = make_inputs()
        del parsed["case-1"]["semantic_frame"]
        with self.assertRaisesRegex(ValueError, "semantic_frame missing"):
            build_dataset(report, gold, parsed)

    def test_rejects_incomplete_or_extra_case_sets(self):
        report, gold, parsed = make_inputs()
        with self.assertRaisesRegex(ValueError, "gold case IDs must exactly match"):
            build_dataset(report, {}, parsed)

    def test_rejects_duplicate_report_case_ids(self):
        report, gold, parsed = make_inputs()
        report["cases"].append(report["cases"][0])
        with self.assertRaisesRegex(ValueError, "duplicate case_id"):
            build_dataset(report, gold, parsed)

    def test_requires_parser_identity_and_version(self):
        report, gold, parsed = make_inputs()
        parsed["case-1"]["parser"] = {"name": "fixture-parser"}
        with self.assertRaisesRegex(ValueError, "parser.name and parser.version"):
            build_dataset(report, gold, parsed)

    def test_preserves_optional_split_from_independent_gold_metadata(self):
        report, gold, parsed = make_inputs()
        gold["case-1"]["split"] = "test"
        out = build_dataset(report, gold, parsed)
        self.assertEqual(out["cases"][0]["split"], "test")
        self.assertEqual(out["cases"][0]["source_group_id"], "source-1")

    def test_rejects_partial_split_metadata(self):
        report, gold, parsed = make_inputs()
        report["cases"].append({
            "case_id": "case-2",
            "structured": {
                "readout": {"decoder": "structured", "roles": []},
                "translation": {"translator": "test", "evidence_level": "synthetic", "text": "Bob helps Alice."},
            },
        })
        gold["case-2"] = {"case_id": "case-2", "source_group_id": "source-2", "gold_frame": frame("bob")}
        parsed["case-2"] = {
            "case_id": "case-2",
            "source_text_sha256": sha256_text("Bob helps Alice."),
            "parser": {"name": "fixture-parser", "version": "0.1"},
            "semantic_frame": frame("bob"),
        }
        gold["case-1"]["split"] = "train"
        with self.assertRaisesRegex(ValueError, "split must be supplied for every case or none"):
            build_dataset(report, gold, parsed)

    def test_rejects_unknown_split_label(self):
        report, gold, parsed = make_inputs()
        gold["case-1"]["split"] = "holdout-ish"
        with self.assertRaisesRegex(ValueError, "gold split must be one of"):
            build_dataset(report, gold, parsed)

    def test_rejects_non_object_jsonl_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            path.write_text("[]\\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "each JSONL record must be an object"):
                load_jsonl(path, "case_id")

    def test_rejects_non_object_report_cases(self):
        report, gold, parsed = make_inputs()
        report["cases"][0] = []
        with self.assertRaisesRegex(ValueError, "each report case must be an object"):
            build_dataset(report, gold, parsed)

    def test_rejects_non_object_gold_records(self):
        report, gold, parsed = make_inputs()
        gold["case-1"] = []
        with self.assertRaisesRegex(ValueError, "gold record 'case-1' must be an object"):
            build_dataset(report, gold, parsed)

    def test_rejects_non_object_proposition_records(self):
        report, gold, parsed = make_inputs()
        parsed["case-1"] = []
        with self.assertRaisesRegex(ValueError, "proposition record 'case-1' must be an object"):
            build_dataset(report, gold, parsed)

    def test_confidence_is_not_promoted_to_probability(self):
        report, gold, parsed = make_inputs()
        out = build_dataset(report, gold, parsed)
        self.assertIn("readout_confidence_uncalibrated", out["cases"][0]["broca_metadata"])
        self.assertNotIn("probability", out["cases"][0]["broca_metadata"])

    def test_cli_writes_scorer_compatible_json(self):
        report, gold, parsed = make_inputs()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "report.json").write_text(json.dumps(report), encoding="utf-8")
            (root / "gold.jsonl").write_text(json.dumps(gold["case-1"]) + "\n", encoding="utf-8")
            (root / "propositions.jsonl").write_text(json.dumps(parsed["case-1"]) + "\n", encoding="utf-8")
            out = root / "adapted.json"
            command = [sys.executable, str(Path(__file__).with_name("adapt_broca_report.py")),
                       "--report", str(root / "report.json"), "--gold", str(root / "gold.jsonl"),
                       "--propositions", str(root / "propositions.jsonl"), "--decoder", "structured", "--out", str(out)]
            run = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, 0, run.stderr)
            result = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(result["cases"][0]["prediction"], frame())
            self.assertEqual(result["case_count"], 1)


if __name__ == "__main__":
    unittest.main()
