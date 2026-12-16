import unittest
from trace_capture_audit import CapturedEvent, ExpectedEvent, audit_capture


class TraceCaptureAuditTests(unittest.TestCase):
    def setUp(self):
        self.channels = {"AGENT_MESSAGE", "MEMORY_READ", "TOOL_CALL", "FINAL_OUTPUT"}
        self.expected = [ExpectedEvent("e1", "AGENT_MESSAGE"),
                         ExpectedEvent("e2", "MEMORY_READ", ("e1",)),
                         ExpectedEvent("e3", "TOOL_CALL", ("e2",)),
                         ExpectedEvent("e4", "FINAL_OUTPUT", ("e3",))]
        self.captured = [CapturedEvent("e1", "AGENT_MESSAGE", 1),
                         CapturedEvent("e2", "MEMORY_READ", 2),
                         CapturedEvent("e3", "TOOL_CALL", 3),
                         CapturedEvent("e4", "FINAL_OUTPUT", 4)]

    def audit(self, captured=None):
        return audit_capture(self.expected, self.captured if captured is None else captured,
                             required_channels=self.channels)

    def test_complete_trace_passes(self):
        self.assertEqual(self.audit().status, "COMPLETE")

    def test_dropped_event_fails_closed(self):
        report = self.audit(self.captured[:-1])
        self.assertEqual(report.status, "INCOMPLETE")
        self.assertEqual(report.missing_event_ids, ("e4",))

    def test_duplicate_event_id_fails_closed(self):
        report = self.audit(self.captured + [self.captured[0]])
        self.assertIn("DUPLICATE_EVENT_IDS", report.issues)

    def test_unexpected_event_fails_closed(self):
        report = self.audit(self.captured + [CapturedEvent("e5", "TOOL_CALL", 5)])
        self.assertEqual(report.unexpected_event_ids, ("e5",))

    def test_wrong_channel_fails_closed(self):
        changed = list(self.captured)
        changed[1] = CapturedEvent("e2", "TOOL_CALL", 2)
        report = self.audit(changed)
        self.assertEqual(report.channel_mismatches, ("e2",))

    def test_missing_required_channel_fails_closed(self):
        report = audit_capture(self.expected, self.captured,
                               required_channels=self.channels | {"CACHE_READ"})
        self.assertEqual(report.missing_channels, ("CACHE_READ",))

    def test_reordered_stream_fails_closed(self):
        changed = [self.captured[0], self.captured[2], self.captured[1], self.captured[3]]
        report = self.audit(changed)
        self.assertIn("SEQUENCE_REGRESSION", report.issues)

    def test_causal_predecessor_violation_fails_closed(self):
        changed = [CapturedEvent("e1", "AGENT_MESSAGE", 1),
                   CapturedEvent("e2", "MEMORY_READ", 3),
                   CapturedEvent("e3", "TOOL_CALL", 2),
                   CapturedEvent("e4", "FINAL_OUTPUT", 4)]
        report = self.audit(changed)
        self.assertIn("CAUSAL_ORDER_VIOLATION", report.issues)

    def test_duplicate_sequence_fails_closed(self):
        changed = list(self.captured)
        changed[2] = CapturedEvent("e3", "TOOL_CALL", 2)
        report = self.audit(changed)
        self.assertIn("DUPLICATE_SEQUENCES", report.issues)

    def test_empty_expected_manifest_rejected(self):
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            audit_capture([], [], required_channels=self.channels)

    def test_expected_manifest_duplicate_rejected(self):
        with self.assertRaisesRegex(ValueError, "expected event IDs"):
            audit_capture(self.expected + [self.expected[0]], self.captured,
                          required_channels=self.channels)

    def test_all_ten_trace_channels_are_supported(self):
        channels = ["AGENT_MESSAGE", "MEMORY_WRITE", "MEMORY_READ", "RETRIEVAL",
                    "TOOL_CALL", "TOOL_RESULT", "HANDOFF", "CACHE_WRITE",
                    "CACHE_READ", "FINAL_OUTPUT"]
        expected = [ExpectedEvent(f"e{i}", channel) for i, channel in enumerate(channels)]
        captured = [CapturedEvent(f"e{i}", channel, i) for i, channel in enumerate(channels)]
        report = audit_capture(expected, captured)
        self.assertEqual(report.status, "COMPLETE")
        self.assertEqual(report.expected_count, 10)

    def test_unknown_channel_rejected(self):
        changed = [CapturedEvent("e1", "NOT_A_CHANNEL", 1)]
        with self.assertRaisesRegex(ValueError, "unknown channel"):
            audit_capture([ExpectedEvent("e1", "AGENT_MESSAGE")], changed,
                          required_channels=self.channels)

    def test_boolean_sequence_rejected(self):
        changed = [CapturedEvent("e1", "AGENT_MESSAGE", True)]
        with self.assertRaisesRegex(ValueError, "sequence"):
            audit_capture([ExpectedEvent("e1", "AGENT_MESSAGE")], changed,
                          required_channels=self.channels)

    def test_cyclic_expected_causal_graph_is_rejected(self):
        cyclic = [ExpectedEvent("a", "AGENT_MESSAGE", ("b",)),
                  ExpectedEvent("b", "TOOL_CALL", ("a",))]
        captured = [CapturedEvent("a", "AGENT_MESSAGE", 1),
                    CapturedEvent("b", "TOOL_CALL", 2)]
        with self.assertRaisesRegex(ValueError, "contains a cycle"):
            audit_capture(cyclic, captured)

    def test_unhashable_expected_event_id_is_rejected_cleanly(self):
        malformed = [ExpectedEvent(["not", "hashable"], "AGENT_MESSAGE")]
        with self.assertRaisesRegex(ValueError, "non-empty strings"):
            audit_capture(malformed, self.captured)

    def test_empty_trace_is_not_complete_when_events_expected(self):
        report = self.audit([])
        self.assertEqual(report.status, "INCOMPLETE")
        self.assertEqual(len(report.missing_event_ids), 4)


if __name__ == "__main__":
    unittest.main()
