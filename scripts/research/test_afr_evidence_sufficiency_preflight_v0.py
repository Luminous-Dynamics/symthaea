# SPDX-License-Identifier: AGPL-3.0-or-later
import hashlib
import importlib.util
from pathlib import Path
import unittest
P = Path(__file__).with_name('afr_evidence_sufficiency_preflight_v0.py')
spec = importlib.util.spec_from_file_location('afr_preflight', P)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

def h(x):
    return hashlib.sha256(x.encode()).hexdigest()

def fixtures():
    cases = []
    preds = []
    for i, lang in enumerate(('en', 'zu', 'xh')):
        pair = f'p{i}'
        family = f'f{i}'
        root = h(f'root-{i}')
        for suffix, good in (('s', True), ('u', False)):
            cid = pair + suffix
            required = ['entity', 'relation', 'time']
            supported = required if good else ['entity', 'relation']
            cases.append({'schema_version': mod.CASE_SCHEMA, 'case_id': cid, 'pair_id': pair, 'family_id': family, 'split': 'development', 'construction': 'deletion', 'query_language': lang, 'evidence_languages': [lang], 'source_root_digests': [root], 'gold_sufficient': good, 'required_facets': required, 'supported_facets': supported, 'scope_aligned': True, 'source_integrity_valid': True, 'gold_reason': 'complete_support' if good else 'missing_required_facet'})
            preds.append({'schema_version': mod.PRED_SCHEMA, 'case_id': cid, 'system_id': 'gate', 'system_revision': 'v1', 'sufficiency_score': 0.9 if good else 0.1, 'score_semantics': 'ordinal_score', 'calibration_protocol_sha256': None, 'decision': 'allow_generation' if good else 'retrieve_more', 'gate_latency_ms': 2.0, 'tokens': 0, 'retrieval_calls': 0, 'generator_calls': 1 if good else 0})
    return (cases, preds)

class PreflightTests(unittest.TestCase):
    def test_perfect_pairwise(self):
        c, p = fixtures()
        r = mod.evaluate(c, p, 'development', 100)
        self.assertEqual(r['systems'][0]['pairwise_accuracy'], 1.0)

    def test_report_splits_languages(self):
        c, p = fixtures()
        r = mod.evaluate(c, p, 'development', 20)
        self.assertEqual(set(r['systems'][0]['per_query_language']), {'en', 'zu', 'xh'})

    def test_duplicate_case_rejected(self):
        c, _ = fixtures()
        c.append(dict(c[0]))
        self.assertRaises(mod.ContractError, mod.validate_cases, c)

    def test_family_split_leak_rejected(self):
        c, _ = fixtures()
        c[0]['split'] = 'calibration'
        self.assertRaises(mod.ContractError, mod.validate_cases, c)

    def test_source_root_split_leak_rejected(self):
        c, _ = fixtures()
        c[0]['split'] = c[1]['split'] = 'calibration'
        c[2]['source_root_digests'] = c[0]['source_root_digests']
        self.assertRaises(mod.ContractError, mod.validate_cases, c)

    def test_wrong_case_label_mechanics_rejected(self):
        c, _ = fixtures()
        c[0]['supported_facets'] = ['entity']
        self.assertRaises(mod.ContractError, mod.validate_cases, c)

    def test_bad_sha_rejected(self):
        c, _ = fixtures()
        c[0]['source_root_digests'] = ['bad']
        self.assertRaises(mod.ContractError, mod.validate_cases, c)

    def test_blocked_generator_call_rejected(self):
        c, p = fixtures()
        p[1]['generator_calls'] = 1
        self.assertRaises(mod.ContractError, mod.validate_predictions, p, c)

    def test_missing_prediction_rejected(self):
        c, p = fixtures()
        self.assertRaises(mod.ContractError, mod.validate_predictions, p[:-1], c)

    def test_split_specific_predictions(self):
        c, p = fixtures()
        c2, p2 = fixtures()
        c2[0]['split'] = 'calibration'
        self.assertRaises(mod.ContractError, mod.evaluate, c, p, 'calibration', 20)

    def test_other_split_prediction_rejected(self):
        c, p = fixtures()
        other_c, other_p = fixtures()
        for row in other_c:
            row['case_id'] += '-q'
            row['pair_id'] += '-q'
            row['family_id'] += '-q'
            row['split'] = 'qualification'
        for row in other_p:
            row['case_id'] += '-q'
        c.extend(other_c)
        self.assertRaises(mod.ContractError, mod.evaluate, c, p + other_p, 'development', 20)

    def test_paired_model_delta(self):
        c, p = fixtures()
        base = []
        for row in p:
            base.append({**row, 'system_id': 'baseline', 'system_revision': 'b1', 'sufficiency_score': 0.5, 'score_semantics': 'ordinal_score', 'calibration_protocol_sha256': None, 'decision': 'retrieve_more', 'generator_calls': 0})
        r = mod.evaluate(c, p + base, 'development', 50)
        self.assertGreater(r['paired_system_comparisons'][0]['delta_pairwise_accuracy_b_minus_a'], 0)

    def test_ordinal_scores_are_not_treated_as_probabilities(self):
        c, p = fixtures()
        r = mod.evaluate(c, p, 'development', 30)
        system = r['systems'][0]
        self.assertEqual(system['score_semantics'], 'ordinal_score')
        self.assertIsNone(system['brier'])
        self.assertIsNone(system['ece_10_bins'])

    def test_calibrated_probability_requires_protocol_digest(self):
        c, p = fixtures()
        for row in p:
            row['score_semantics'] = 'calibrated_probability'
            row['calibration_protocol_sha256'] = 'a' * 64
        r = mod.evaluate(c, p, 'development', 30)
        self.assertIsNotNone(r['systems'][0]['brier'])
        self.assertIsNotNone(r['systems'][0]['ece_10_bins'])

    def test_calibrated_probability_without_digest_rejected(self):
        c, p = fixtures()
        p[0]['score_semantics'] = 'calibrated_probability'
        self.assertRaises(mod.ContractError, mod.validate_predictions, p, c)

    def test_ordinal_score_cannot_claim_calibration_digest(self):
        c, p = fixtures()
        p[0]['calibration_protocol_sha256'] = 'a' * 64
        self.assertRaises(mod.ContractError, mod.validate_predictions, p, c)

    def test_system_cannot_mix_score_semantics(self):
        c, p = fixtures()
        p[0]['score_semantics'] = 'calibrated_probability'
        p[0]['calibration_protocol_sha256'] = 'a' * 64
        self.assertRaises(mod.ContractError, mod.validate_predictions, p, c)

if __name__ == '__main__':
    unittest.main()