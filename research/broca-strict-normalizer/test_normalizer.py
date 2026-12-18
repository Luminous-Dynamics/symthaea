import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from normalize_llm_response import normalize_record, parse_response, sha256_text

ADAPTER_DIR = Path(__file__).resolve().parents[1] / "broca-output-adapter"
sys.path.insert(0, str(ADAPTER_DIR))
from adapt_broca_report import build_dataset  # noqa: E402


def response(causal="no", negated="no", subject_role="Agent", object_role="Patient"):
    return f"""FACT:
  ENTITY: Alice | Person | 0.99
  ENTITY: Bob | Person | 0.98
  RELATION: Alice | helps | Bob | {causal} | {negated} | 0.72
  ROLE: Alice = {subject_role}
  ROLE: Bob = {object_role}
"""


class StrictNormalizerTests(unittest.TestCase):
    def record(self, extraction=None):
        return {
            "case_id": "c-1",
            "source_text": "Alice helps Bob.",
            "extraction_response": extraction if extraction is not None else response(),
        }

    def test_emits_hash_bound_frame_and_unknown_unrepresented_dimensions(self):
        out = normalize_record(self.record())
        self.assertEqual(out["source_text_sha256"], sha256_text("Alice helps Bob."))
        frame = out["semantic_frame"]
        self.assertEqual(frame["arguments"], {"AGENT": "Alice", "PATIENT": "Bob"})
        self.assertEqual(frame["polarity"], "positive")
        self.assertEqual(frame["modality"], "unknown")
        self.assertEqual(frame["epistemic"], "unknown")
        self.assertEqual(frame["temporal"], {"relation": "unknown", "interval_ref": "unknown"})
        self.assertEqual(frame["evidence_refs"], [f"sha256:{sha256_text('Alice helps Bob.')}"])

    def test_maps_explicit_negation_without_defaulting_missing_fields(self):
        out = normalize_record(self.record(response(negated="yes")))
        self.assertEqual(out["semantic_frame"]["polarity"], "negative")

    def test_accepts_causality_only_with_cause_result_roles(self):
        text = response(causal="yes", subject_role="Cause", object_role="Result").replace("helps", "causes")
        out = normalize_record(self.record(text))
        self.assertEqual(out["semantic_frame"]["causal_relation"], {"relation": "causes", "target_event": "Bob"})

    def test_rejects_causal_flag_without_cause_result_roles(self):
        with self.assertRaisesRegex(ValueError, "causal=yes requires"):
            parse_response(response(causal="yes"))

    def test_rejects_implicit_causal_boolean(self):
        with self.assertRaisesRegex(ValueError, "RELATION requires.*causal"):
            parse_response(response(causal=""))

    def test_rejects_implicit_negation_boolean(self):
        with self.assertRaisesRegex(ValueError, "explicit yes/no"):
            parse_response(response(negated="unknown"))

    def test_rejects_missing_endpoint_role(self):
        source = """FACT:
  ENTITY: Alice | Person | 0.99
  ENTITY: Bob | Person | 0.98
  RELATION: Alice | helps | Bob | no | no | 0.72
  ROLE: Alice = Agent
"""
        with self.assertRaisesRegex(ValueError, "ROLE assignments must cover exactly.*missing"):
            parse_response(source)

    def test_rejects_missing_endpoint_entity(self):
        source = """FACT:
  ENTITY: Alice | Person | 0.99
  RELATION: Alice | helps | Bob | no | no | 0.72
  ROLE: Alice = Agent
  ROLE: Bob = Patient
"""
        with self.assertRaisesRegex(ValueError, "ROLE assignments must cover exactly.*unknown"):
            parse_response(source)

    def test_rejects_multiple_relations_in_one_fact(self):
        source = response() + "  RELATION: Bob | knows | Alice | no | no | 0.7\n"
        with self.assertRaisesRegex(ValueError, "exactly one RELATION"):
            parse_response(source)

    def test_rejects_multiple_fact_blocks(self):
        with self.assertRaisesRegex(ValueError, "exactly one FACT block"):
            parse_response(response() + "FACT:\n  ENTITY: Carol | Person | 0.9\n")

    def test_rejects_duplicate_role_assignment(self):
        with self.assertRaisesRegex(ValueError, "duplicate ROLE"):
            parse_response(response() + "  ROLE: Alice = Agent\n")

    def test_rejects_role_collision(self):
        with self.assertRaisesRegex(ValueError, "semantic role collision"):
            parse_response(response(subject_role="Agent", object_role="Agent"))

    def test_rejects_unknown_entity_type_instead_of_concept_fallback(self):
        source = response().replace("Person", "alien-kind")
        with self.assertRaisesRegex(ValueError, "unsupported or unknown entity type"):
            parse_response(source)

    def test_rejects_out_of_range_confidence(self):
        source = response().replace("0.72", "1.2")
        with self.assertRaisesRegex(ValueError, r"in \[0, 1\]"):
            parse_response(source)

    def test_rejects_unrecognized_lines_instead_of_silently_ignoring_them(self):
        with self.assertRaisesRegex(ValueError, "unsupported response line"):
            parse_response(response() + "  COMMENT: likely true\n")

    def test_preserves_all_explicitly_role_labelled_arguments(self):
        source = response() + "  ENTITY: Knife | Artifact | 0.91\n  ROLE: Knife = Instrument\n"
        out = normalize_record(self.record(source))
        self.assertEqual(out["semantic_frame"]["arguments"], {
            "AGENT": "Alice", "PATIENT": "Bob", "INSTRUMENT": "Knife"
        })
        self.assertEqual(len(out["parser"]["entity_metadata"]), 3)

    def test_rejects_unassigned_declared_entity(self):
        source = response() + "  ENTITY: Carol | Person | 0.9\n"
        with self.assertRaisesRegex(ValueError, "ROLE assignments must cover exactly"):
            parse_response(source)

    def test_rejects_two_entities_collapsing_to_one_role(self):
        source = response() + "  ENTITY: Carol | Person | 0.9\n  ROLE: Carol = Patient\n"
        with self.assertRaisesRegex(ValueError, "semantic role collision"):
            parse_response(source)

    def test_cli_emits_jsonl_sidecar(self):
        row = self.record()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inp = root / "input.jsonl"
            out = root / "sidecar.jsonl"
            inp.write_text(json.dumps(row) + "\n", encoding="utf-8")
            result = subprocess.run([
                sys.executable,
                str(Path(__file__).with_name("normalize_llm_response.py")),
                "--input", str(inp), "--out", str(out),
            ], capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            normalized = json.loads(out.read_text(encoding="utf-8").strip())
            self.assertEqual(normalized["case_id"], "c-1")
            self.assertEqual(normalized["parser"]["name"], "symthaea-strict-llm-frame-normalizer")

    def test_sidecar_passes_through_parent_output_adapter(self):
        generated = "Alice helps Bob."
        normalized = normalize_record(self.record())
        report = {
            "suite_id": "BROCA-STRICT-NORMALIZER-INTEGRATION",
            "cases": [{
                "case_id": "c-1",
                "structured": {
                    "readout": {"decoder": "structured", "intent": "report", "surface": "AGENT:Alice ACTION:HELP PATIENT:Bob", "roles": []},
                    "translation": {"translator": "synthetic-test", "evidence_level": "synthetic", "text": generated},
                },
            }],
        }
        gold = {
            "c-1": {
                "case_id": "c-1",
                "source_group_id": "source-1",
                "gold_frame": normalized["semantic_frame"],
            },
        }
        adapted = build_dataset(report, gold, {"c-1": normalized}, decoder="structured")
        self.assertEqual(adapted["case_count"], 1)
        self.assertEqual(adapted["cases"][0]["prediction"], normalized["semantic_frame"])
        self.assertEqual(adapted["cases"][0]["proposition_parser"]["name"], "symthaea-strict-llm-frame-normalizer")
        self.assertEqual(adapted["cases"][0]["source_text_sha256"], sha256_text(generated))

    def test_cli_fails_closed_on_any_invalid_record(self):
        good = self.record()
        bad = self.record(response(causal="yes"))
        bad["case_id"] = "c-2"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inp = root / "input.jsonl"
            out = root / "sidecar.jsonl"
            inp.write_text("\n".join(json.dumps(x) for x in (good, bad)) + "\n", encoding="utf-8")
            result = subprocess.run([
                sys.executable,
                str(Path(__file__).with_name("normalize_llm_response.py")),
                "--input", str(inp), "--out", str(out),
            ], capture_output=True, text=True, check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
