# SPDX-License-Identifier: Apache-2.0
import json
import unittest
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import validate_trgg as trgg

class TRGGContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models=json.loads((ROOT/'model_fixtures.json').read_text())
    def test_schema_is_valid_2020_12(self):
        trgg.Draft202012Validator.check_schema(trgg.SCHEMA)
    def test_all_three_domain_fixtures_validate(self):
        count,errors=trgg.validate_registry()
        self.assertEqual(count,6)
        self.assertEqual(errors,[])
    def test_causal_precedence_requires_partial_order(self):
        m=json.loads(json.dumps(self.models[0]));m['relations'][0]['ordering']='ordered'
        self.assertTrue(any('causal_precedence requires a partial order' in e for e in trgg.semantic_errors(m,{x['model_id'] for x in self.models})))
    def test_structural_translation_cannot_claim_phenomenology(self):
        m=json.loads(json.dumps(self.models[2]));m['translations'][0]['preserves'].append('subjective_experience')
        self.assertTrue(any('structural-only translation cannot claim' in e for e in trgg.semantic_errors(m,{x['model_id'] for x in self.models})))
    def test_commutation_claim_requires_evidence(self):
        m=json.loads(json.dumps(self.models[0]));m['rewrites'][0]['commutation']='commutes'
        self.assertTrue(any('commutation claim requires evidence_refs' in e for e in trgg.semantic_errors(m,{x['model_id'] for x in self.models})))
    def test_empirical_phenomenology_requires_preregistered_measurement(self):
        m=json.loads(json.dumps(self.models[2]));m['phenomenology_status']='empirical_claim'
        self.assertTrue(any('requires preregistered measurement evidence' in e for e in trgg.semantic_errors(m,{x['model_id'] for x in self.models})))
    def test_translation_target_must_resolve(self):
        m=json.loads(json.dumps(self.models[2]));m['translations'][0]['target_model']='missing-model'
        self.assertTrue(any('target model absent from registry' in e for e in trgg.semantic_errors(m,{x['model_id'] for x in self.models})))

    def test_registry_includes_shared_grammar_chain_and_bell_references(self):
        ids={model["model_id"] for model in self.models}
        self.assertIn("shared-grammar-reference-v0.1", ids)
        self.assertIn("chain-theory-qutrit-qubit-finite-reference-v0.1", ids)
        self.assertIn("quantum-bell-state-exact-witness-v0.1", ids)

    def test_formal_grammar_relations_are_typed(self):
        m=next(x for x in self.models if x["domain"]=="formal_system")
        semantics={r["semantics"] for r in m["relations"]}
        self.assertIn("grammar_derivation", semantics)
        self.assertIn("world_instantiation", semantics)
        self.assertTrue(all(r["from"] in {n["id"] for n in m["nodes"]} and r["to"] in {n["id"] for n in m["nodes"]} for r in m["relations"]))

    def test_chain_theory_fixture_keeps_photon_mapping_as_conjecture(self):
        m=next(x for x in self.models if x["model_id"].startswith("chain-theory-"))
        text=" ".join(m["non_claims"]).lower()
        self.assertIn("photon", text)
        self.assertIn("conjectural", text)
        self.assertTrue(any(i["id"]=="exact-arithmetic-result" and i["status"]=="finite_check" for i in m["invariants"]))

    def test_bell_fixture_does_not_claim_a_full_gpt_reconstruction(self):
        m=next(x for x in self.models if x["model_id"]=="quantum-bell-state-exact-witness-v0.1")
        text=" ".join(m["non_claims"]).lower()
        self.assertIn("does not uniquely reconstruct", text)
        self.assertTrue(any(i["id"]=="tsirelson-bound-attainment-under-declared-assumptions" for i in m["invariants"]))

if __name__=='__main__': unittest.main()
