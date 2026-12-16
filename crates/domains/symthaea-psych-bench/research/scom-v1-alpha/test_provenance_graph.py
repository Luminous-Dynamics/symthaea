import unittest
from provenance_graph import ProvenanceGraph

class ProvenanceGraphTests(unittest.TestCase):
    def setUp(self):
        self.graph = ProvenanceGraph()
        self.graph.add_source("source:private-note")
        self.graph.add_source("source:calendar-event")

    def test_projection_inherits_source_root(self):
        self.graph.derive("hdc:projection-1", ["source:private-note"], transform_id="hdc-projection")
        self.assertEqual(self.graph.roots("hdc:projection-1"), ("source:private-note",))

    def test_summary_of_two_sources_inherits_both_roots(self):
        self.graph.derive("summary:1", ["source:private-note", "source:calendar-event"], transform_id="summarize")
        self.assertEqual(self.graph.roots("summary:1"), ("source:calendar-event", "source:private-note"))

    def test_nested_transforms_keep_original_roots(self):
        self.graph.derive("summary:1", ["source:private-note"], transform_id="summarize")
        self.graph.derive("embedding:1", ["summary:1"], transform_id="embed")
        self.graph.derive("memory:1", ["embedding:1"], transform_id="persist")
        self.assertEqual(self.graph.roots("memory:1"), ("source:private-note",))
        self.assertEqual(self.graph.transformations("memory:1"), ("summarize", "embed", "persist"))

    def test_redaction_receipt_does_not_erase_ancestry(self):
        self.graph.derive("redacted:1", ["source:private-note"], transform_id="redact", receipt_ref="receipt:redact-1")
        self.assertEqual(self.graph.roots("redacted:1"), ("source:private-note",))
        self.assertEqual(self.graph.node("redacted:1").receipt_ref, "receipt:redact-1")

    def test_claimed_subset_of_roots_is_not_complete(self):
        self.graph.derive("combined:1", ["source:private-note", "source:calendar-event"], transform_id="combine")
        self.assertFalse(self.graph.verify_declared_roots("combined:1", ["source:private-note"]))

    def test_exact_roots_verify(self):
        self.graph.derive("combined:1", ["source:private-note", "source:calendar-event"], transform_id="combine")
        self.assertTrue(self.graph.verify_declared_roots("combined:1", ["source:private-note", "source:calendar-event"]))

    def test_unknown_parent_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown parent refs"):
            self.graph.derive("orphan", ["missing"], transform_id="summarize")

    def test_no_parentless_derived_object(self):
        with self.assertRaisesRegex(ValueError, "at least one parent"):
            self.graph.derive("orphan", [], transform_id="summarize")

    def test_duplicate_parent_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate parent"):
            self.graph.derive("orphan", ["source:private-note", "source:private-note"], transform_id="summarize")

    def test_duplicate_node_ref_rejected(self):
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.graph.derive("source:private-note", ["source:calendar-event"], transform_id="bad")

    def test_missing_redaction_receipt_rejected_when_declared(self):
        with self.assertRaisesRegex(ValueError, "receipt_ref"):
            self.graph.derive("redacted:1", ["source:private-note"], transform_id="redact", receipt_ref=" ")

    def test_unknown_output_ref_is_not_treated_as_source(self):
        with self.assertRaisesRegex(ValueError, "unknown provenance ref"):
            self.graph.roots("not-found")

    def test_transform_order_is_deterministic_for_parent_order(self):
        self.graph.derive("left", ["source:private-note"], transform_id="left-transform")
        self.graph.derive("right", ["source:calendar-event"], transform_id="right-transform")
        self.graph.derive("combined-a", ["left", "right"], transform_id="combine")
        self.graph.derive("combined-b", ["right", "left"], transform_id="combine")
        self.assertEqual(self.graph.roots("combined-a"), self.graph.roots("combined-b"))

if __name__ == "__main__":
    unittest.main()
