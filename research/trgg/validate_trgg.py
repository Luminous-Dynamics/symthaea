# SPDX-License-Identifier: Apache-2.0
"""Schema and semantic boundary validator for TRGG v0.1."""
from __future__ import annotations
import json
from pathlib import Path
from jsonschema import Draft202012Validator
ROOT=Path(__file__).resolve().parent
SCHEMA=json.loads((ROOT/'schema/trgg-model.schema.json').read_text())
Draft202012Validator.check_schema(SCHEMA)
VALIDATOR=Draft202012Validator(SCHEMA)
FORBIDDEN_STRUCTURAL={'causal_order','probability','amplitude','observable_prediction','phenomenology','physical_causal_meaning','spacetime_metric','subjective_experience'}
def semantic_errors(model:dict, registry_ids:set[str])->list[str]:
    errors=[]
    node_ids={n['id'] for n in model['nodes']}
    invariant_ids={i['id'] for i in model['invariants']}
    evidence_ids={e['id'] for e in model['evidence']}
    for rel in model['relations']:
        if rel['from'] not in node_ids or rel['to'] not in node_ids:
            errors.append(f"relation {rel['id']}: unknown node reference")
        if rel['semantics']=='causal_precedence':
            if rel['ordering']!='partially_ordered' or not {'irreflexive','transitive','acyclic'} <= set(rel['properties']):
                errors.append('causal_precedence requires a partial order with irreflexive, transitive, acyclic properties')
    for rule in model['rewrites']:
        for inv in rule['preserves']:
            if inv not in invariant_ids: errors.append(f"rewrite {rule['id']}: unknown invariant {inv}")
        for ref in rule['evidence_refs']:
            if ref not in evidence_ids: errors.append(f"rewrite {rule['id']}: unknown evidence {ref}")
        if rule['commutation'] in ('commutes','does_not_commute') and not rule['evidence_refs']:
            errors.append(f"rewrite {rule['id']}: commutation claim requires evidence_refs")
    for inv in model['invariants']:
        for ref in inv['evidence_refs']:
            if ref not in evidence_ids: errors.append(f"invariant {inv['id']}: unknown evidence {ref}")
    for trans in model['translations']:
        if trans['target_model'] not in registry_ids: errors.append(f"translation {trans['id']}: target model absent from registry")
        if trans['scope']=='structural' and set(trans['preserves']) & FORBIDDEN_STRUCTURAL:
            errors.append(f"translation {trans['id']}: structural-only translation cannot claim operational, predictive or phenomenal preservation")
    if model['phenomenology_status']=='empirical_claim':
        if not any(e['class']=='measurement' and e.get('preregistered') is True for e in model['evidence']):
            errors.append('empirical phenomenology claim requires preregistered measurement evidence')
    return errors
def validate_registry()->tuple[int,list[str]]:
    models=json.loads((ROOT/'model_fixtures.json').read_text())
    ids={m['model_id'] for m in models}
    errors=[]
    if len(ids)!=len(models): errors.append('model_id values must be unique')
    for model in models:
        errors.extend(e.message for e in VALIDATOR.iter_errors(model))
        errors.extend(semantic_errors(model,ids))
    return len(models),errors
if __name__=='__main__':
    count,errors=validate_registry()
    print(f'TRGG models validated: {count}; errors: {len(errors)}')
    for error in errors: print(error)
    raise SystemExit(1 if errors else 0)
