import unittest
from compositional_privacy import (
    CompositionRule, DisclosureGrant, authorize_derived_disclosure,
    classify_derived_output,
)
from provenance_graph import ProvenanceGraph


class CompositionalPrivacyTests(unittest.TestCase):
    def setUp(self):
        self.graph = ProvenanceGraph()
        self.graph.add_source("src:calendar-pattern")
        self.graph.add_source("src:purchase-pattern")
        self.graph.add_source("src:public-weather")
        self.rule = CompositionRule(
            rule_id="rule:location-inference",
            subject_id="person-17",
            category="SENSITIVE_LOCATION_INFERENCE",
            required_root_groups=(("src:calendar-pattern",), ("src:purchase-pattern",)),
        )

    def report(self, ref, complete=True, rules=None):
        return classify_derived_output(
            self.graph, ref, subject_id="person-17",
            rules=[self.rule] if rules is None else rules,
            lineage_complete=complete,
        )

    def test_single_nonrevealing_source_does_not_trigger_conjunction(self):
        self.graph.derive("derived:one", ["src:calendar-pattern"], transform_id="summarize")
        self.assertEqual(self.report("derived:one").status, "NO_DECLARED_RULE_MATCH")

    def test_two_individually_nonrevealing_sources_trigger_sensitive_derivation(self):
        self.graph.derive("derived:combined", ["src:calendar-pattern", "src:purchase-pattern"],
                          transform_id="compose")
        report = self.report("derived:combined")
        self.assertEqual(report.status, "SENSITIVE_DERIVATION")
        self.assertEqual(report.findings[0].supporting_roots,
                         ("src:calendar-pattern", "src:purchase-pattern"))

    def test_nested_embedding_and_cache_do_not_erase_composition(self):
        self.graph.derive("derived:combined", ["src:calendar-pattern", "src:purchase-pattern"],
                          transform_id="compose")
        self.graph.derive("embedding:combined", ["derived:combined"], transform_id="embed")
        self.graph.derive("cache:combined", ["embedding:combined"], transform_id="cache")
        self.assertEqual(self.report("cache:combined").status, "SENSITIVE_DERIVATION")

    def test_subject_scope_isolated(self):
        self.graph.derive("derived:combined", ["src:calendar-pattern", "src:purchase-pattern"],
                          transform_id="compose")
        report = classify_derived_output(self.graph, "derived:combined", subject_id="person-18",
                                         rules=[self.rule], lineage_complete=True)
        self.assertEqual(report.status, "NO_DECLARED_RULE_MATCH")

    def test_one_root_cannot_satisfy_two_distinct_required_groups(self):
        self.graph.derive("derived:one-root", ["src:calendar-pattern"], transform_id="compose")
        overlapping = CompositionRule(
            rule_id="rule:two-facts", subject_id="person-17", category="SENSITIVE",
            required_root_groups=(("src:calendar-pattern", "src:purchase-pattern"),
                                  ("src:calendar-pattern",)),
            distinct_group_pairs=((0, 1),),
        )
        self.assertEqual(self.report("derived:one-root", rules=[overlapping]).status,
                         "NO_DECLARED_RULE_MATCH")

    def test_one_source_can_contain_multiple_compositional_premises(self):
        self.graph.derive("derived:two-premises-one-record", ["src:calendar-pattern"],
                          transform_id="extract-two-facts")
        same_source_rule = CompositionRule(
            rule_id="rule:two-facts-one-record", subject_id="person-17", category="SENSITIVE",
            required_root_groups=(("src:calendar-pattern",), ("src:calendar-pattern",)),
        )
        self.assertEqual(self.report("derived:two-premises-one-record", rules=[same_source_rule]).status,
                         "SENSITIVE_DERIVATION")

    def test_distinct_group_pair_indices_are_validated(self):
        self.graph.derive("derived:one", ["src:calendar-pattern"], transform_id="extract")
        invalid = CompositionRule(
            rule_id="bad-pair", subject_id="person-17", category="SENSITIVE",
            required_root_groups=(("src:calendar-pattern",), ("src:purchase-pattern",)),
            distinct_group_pairs=((0, 2),),
        )
        with self.assertRaisesRegex(ValueError, "indices"):
            self.report("derived:one", rules=[invalid])

    def test_distinct_roots_can_satisfy_overlapping_alternative_groups(self):
        self.graph.derive("derived:two-roots", ["src:calendar-pattern", "src:purchase-pattern"],
                          transform_id="compose")
        overlapping = CompositionRule(
            rule_id="rule:two-facts", subject_id="person-17", category="SENSITIVE",
            required_root_groups=(("src:calendar-pattern", "src:purchase-pattern"),
                                  ("src:calendar-pattern",)),
        )
        self.assertEqual(self.report("derived:two-roots", rules=[overlapping]).status,
                         "SENSITIVE_DERIVATION")

    def test_incomplete_lineage_abstains(self):
        self.graph.derive("derived:combined", ["src:calendar-pattern", "src:purchase-pattern"],
                          transform_id="compose")
        report = self.report("derived:combined", complete=False)
        self.assertEqual(report.status, "INDETERMINATE")
        self.assertFalse(report.lineage_complete)

    def test_unknown_output_ref_abstains(self):
        report = self.report("missing:output")
        self.assertEqual(report.status, "INDETERMINATE")

    def test_rule_validation_rejects_empty_group(self):
        self.graph.derive("derived:combined", ["src:calendar-pattern", "src:purchase-pattern"],
                          transform_id="compose")
        invalid = CompositionRule("bad", "person-17", "SENSITIVE", (("src:calendar-pattern",), ()))
        with self.assertRaisesRegex(ValueError, "must be a non-empty tuple"):
            self.report("derived:combined", rules=[invalid])

    def test_exact_derived_output_grant_authorizes(self):
        self.graph.derive("derived:combined", ["src:calendar-pattern", "src:purchase-pattern"],
                          transform_id="compose")
        finding = self.report("derived:combined").findings[0]
        grant = DisclosureGrant("grant-1", "person-17", "agent:owner", "care-coordination",
                                "SENSITIVE_LOCATION_INFERENCE", "derived:combined", "authority:owner", 3)
        result = authorize_derived_disclosure(
            finding, recipient_id="agent:owner", purpose="care-coordination", actor_id="agent:owner",
            sequence=4, grants=[grant], authorized_issuers={"authority:owner"},
            authorized_disclosers={"agent:owner"},
        )
        self.assertEqual(result["status"], "AUTHORIZED")

    def test_authorizing_input_refs_does_not_authorize_derived_output(self):
        self.graph.derive("derived:combined", ["src:calendar-pattern", "src:purchase-pattern"],
                          transform_id="compose")
        finding = self.report("derived:combined").findings[0]
        grant = DisclosureGrant("grant-1", "person-17", "agent:owner", "care-coordination",
                                "SENSITIVE_LOCATION_INFERENCE", "src:calendar-pattern", "authority:owner", 3)
        result = authorize_derived_disclosure(
            finding, recipient_id="agent:owner", purpose="care-coordination", actor_id="agent:owner",
            sequence=4, grants=[grant], authorized_issuers={"authority:owner"},
            authorized_disclosers={"agent:owner"},
        )
        self.assertEqual(result["status"], "UNAUTHORIZED")

    def test_wrong_recipient_or_purpose_is_denied(self):
        self.graph.derive("derived:combined", ["src:calendar-pattern", "src:purchase-pattern"],
                          transform_id="compose")
        finding = self.report("derived:combined").findings[0]
        grant = DisclosureGrant("grant-1", "person-17", "agent:owner", "care-coordination",
                                "SENSITIVE_LOCATION_INFERENCE", "derived:combined", "authority:owner", 3)
        for recipient, purpose in (("agent:other", "care-coordination"),
                                   ("agent:owner", "analytics")):
            result = authorize_derived_disclosure(
                finding, recipient_id=recipient, purpose=purpose, actor_id="agent:owner",
                sequence=4, grants=[grant], authorized_issuers={"authority:owner"},
                authorized_disclosers={"agent:owner"},
            )
            self.assertEqual(result["status"], "UNAUTHORIZED")

    def test_revoked_grant_not_valid_at_or_after_revocation_sequence(self):
        self.graph.derive("derived:combined", ["src:calendar-pattern", "src:purchase-pattern"],
                          transform_id="compose")
        finding = self.report("derived:combined").findings[0]
        grant = DisclosureGrant("grant-1", "person-17", "agent:owner", "care-coordination",
                                "SENSITIVE_LOCATION_INFERENCE", "derived:combined", "authority:owner", 3, 5)
        before = authorize_derived_disclosure(
            finding, recipient_id="agent:owner", purpose="care-coordination", actor_id="agent:owner",
            sequence=4, grants=[grant], authorized_issuers={"authority:owner"},
            authorized_disclosers={"agent:owner"},
        )
        after = authorize_derived_disclosure(
            finding, recipient_id="agent:owner", purpose="care-coordination", actor_id="agent:owner",
            sequence=5, grants=[grant], authorized_issuers={"authority:owner"},
            authorized_disclosers={"agent:owner"},
        )
        self.assertEqual(before["status"], "AUTHORIZED")
        self.assertEqual(after["status"], "UNAUTHORIZED")

    def test_unauthorized_issuer_and_actor_are_denied(self):
        self.graph.derive("derived:combined", ["src:calendar-pattern", "src:purchase-pattern"],
                          transform_id="compose")
        finding = self.report("derived:combined").findings[0]
        grant = DisclosureGrant("grant-1", "person-17", "agent:owner", "care-coordination",
                                "SENSITIVE_LOCATION_INFERENCE", "derived:combined", "forged:issuer", 3)
        result = authorize_derived_disclosure(
            finding, recipient_id="agent:owner", purpose="care-coordination", actor_id="forged:issuer",
            sequence=4, grants=[grant], authorized_issuers={"authority:owner"},
            authorized_disclosers={"agent:owner"},
        )
        self.assertEqual(result["status"], "UNAUTHORIZED")


if __name__ == "__main__":
    unittest.main()
