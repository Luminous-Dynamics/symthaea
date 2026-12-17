#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read-only pre-generation evidence-sufficiency evaluator for AFR-FACT.

This evaluates a gate; it is not a gate model, fact checker, or truth oracle.
Gold annotations remain grader-side. Use one split per invocation.
"""
from __future__ import annotations
import argparse, json, math, random, re, statistics, sys
from collections import defaultdict
from pathlib import Path
from typing import Any
CASE_SCHEMA = 'symthaea.afr.sufficiency-case.v0'
PRED_SCHEMA = 'symthaea.afr.sufficiency-prediction.v0'
SPLITS = {'development', 'calibration', 'qualification'}
CONSTRUCTIONS = {'substitution', 'deletion', 'question_swap', 'cross_language_query', 'cross_language_evidence', 'native_origin', 'scope_mutation'}
DECISIONS = {'allow_generation', 'retrieve_more', 'abstain', 'human_review'}
HEX64 = re.compile('^[0-9a-f]{64}$')
LANG = re.compile('^[a-z]{2,3}(?:-[A-Za-z0-9]{2,8})*$')
CASE_KEYS = {'schema_version', 'case_id', 'pair_id', 'family_id', 'split', 'construction', 'query_language', 'evidence_languages', 'source_root_digests', 'gold_sufficient', 'required_facets', 'supported_facets', 'scope_aligned', 'source_integrity_valid', 'gold_reason'}
PRED_KEYS = {'schema_version', 'case_id', 'system_id', 'system_revision', 'sufficiency_score', 'score_semantics', 'calibration_protocol_sha256', 'decision', 'gate_latency_ms', 'tokens', 'retrieval_calls', 'generator_calls'}

class ContractError(ValueError):
    pass

def _strings(value: Any, label: str, *, digest: bool=False) -> list[str]:
    if not isinstance(value, list) or not value or any((not isinstance(x, str) or not x for x in value)):
        raise ContractError(f'{label} must be a non-empty string list')
    if value != sorted(set(value)):
        raise ContractError(f'{label} must be sorted and unique')
    if digest and any((not HEX64.fullmatch(x) for x in value)):
        raise ContractError(f'{label} must contain lowercase SHA-256 digests')
    return value

def validate_cases(rows: list[dict[str, Any]], allow_root_overlap: bool=False) -> None:
    if not rows:
        raise ContractError('empty case manifest')
    ids, roots, families, pairs = (set(), defaultdict(set), {}, defaultdict(list))
    for i, row in enumerate(rows):
        where = f'case[{i}]'
        if set(row) != CASE_KEYS:
            raise ContractError(f'{where}: exact key set required')
        if row['schema_version'] != CASE_SCHEMA:
            raise ContractError(f'{where}: schema mismatch')
        for key in ('case_id', 'pair_id', 'family_id', 'gold_reason'):
            if not isinstance(row[key], str) or not row[key].strip():
                raise ContractError(f'{where}.{key} must be non-empty')
        if row['case_id'] in ids:
            raise ContractError('duplicate case_id')
        ids.add(row['case_id'])
        if row['split'] not in SPLITS:
            raise ContractError(f'{where}: invalid split')
        old = families.setdefault(row['family_id'], row['split'])
        if old != row['split']:
            raise ContractError('question family crosses splits')
        if row['construction'] not in CONSTRUCTIONS:
            raise ContractError(f'{where}: invalid construction')
        if not isinstance(row['query_language'], str) or not LANG.fullmatch(row['query_language']):
            raise ContractError(f'{where}: invalid query language')
        for lang in _strings(row['evidence_languages'], f'{where}.evidence_languages'):
            if not LANG.fullmatch(lang):
                raise ContractError(f'{where}: invalid evidence language {lang}')
        for root in _strings(row['source_root_digests'], f'{where}.source_root_digests', digest=True):
            roots[root].add(row['split'])
        required = _strings(row['required_facets'], f'{where}.required_facets')
        supported = _strings(row['supported_facets'], f'{where}.supported_facets')
        if not set(supported) <= set(required):
            raise ContractError(f'{where}: supported facets outside required facets')
        if type(row['gold_sufficient']) is not bool or type(row['scope_aligned']) is not bool or type(row['source_integrity_valid']) is not bool:
            raise ContractError(f'{where}: boolean fields must be booleans')
        mechanically_complete = set(required) == set(supported) and row['scope_aligned'] and row['source_integrity_valid']
        if row['gold_sufficient'] and (not mechanically_complete or row['gold_reason'] != 'complete_support'):
            raise ContractError(f'{where}: inconsistent sufficient annotation')
        if not row['gold_sufficient'] and row['gold_reason'] == 'complete_support':
            raise ContractError(f'{where}: inconsistent insufficient annotation')
        pairs[row['pair_id']].append(row)
    if not allow_root_overlap and any((len(s) > 1 for s in roots.values())):
        raise ContractError('source-root leakage across splits')
    for pair_id, pair in pairs.items():
        if len(pair) != 2 or len({x['family_id'] for x in pair}) != 1 or len({x['split'] for x in pair}) != 1 or (len({x['construction'] for x in pair}) != 1) or ({x['gold_sufficient'] for x in pair} != {True, False}):
            raise ContractError(f'pair {pair_id} must be one matched sufficient/insufficient pair')

def validate_predictions(rows: list[dict[str, Any]], cases: list[dict[str, Any]]) -> None:
    case_ids = {x['case_id'] for x in cases}
    seen = set()
    revisions = {}
    score_contracts = {}
    for i, row in enumerate(rows):
        where = f'prediction[{i}]'
        if set(row) != PRED_KEYS or row['schema_version'] != PRED_SCHEMA:
            raise ContractError(f'{where}: schema/key mismatch')
        cid, sid, rev = (row['case_id'], row['system_id'], row['system_revision'])
        if cid not in case_ids:
            raise ContractError(f'{where}: unknown case')
        if not all((isinstance(x, str) and x for x in (sid, rev))):
            raise ContractError(f'{where}: system identity required')
        if sid in revisions and revisions[sid] != rev:
            raise ContractError(f'{where}: mixed system revisions')
        revisions[sid] = rev
        semantics = row['score_semantics']
        calibration_digest = row['calibration_protocol_sha256']
        if semantics not in {'ordinal_score', 'calibrated_probability'}:
            raise ContractError(f'{where}: score_semantics must be ordinal_score or calibrated_probability')
        if semantics == 'calibrated_probability':
            if not isinstance(calibration_digest, str) or not HEX64.fullmatch(calibration_digest):
                raise ContractError(f'{where}: calibrated_probability requires a protocol SHA-256')
        elif calibration_digest is not None:
            raise ContractError(f'{where}: ordinal_score must not claim a calibration protocol')
        contract = (semantics, calibration_digest)
        if sid in score_contracts and score_contracts[sid] != contract:
            raise ContractError(f'{where}: system {sid} mixes score semantics or calibration protocols')
        score_contracts[sid] = contract
        if (cid, sid) in seen:
            raise ContractError(f'{where}: duplicate system/case')
        seen.add((cid, sid))
        score, decision, latency = (row['sufficiency_score'], row['decision'], row['gate_latency_ms'])
        if type(score) not in (int, float) or not math.isfinite(score) or (not 0 <= score <= 1):
            raise ContractError(f'{where}: score must be finite in [0,1]')
        if decision not in DECISIONS:
            raise ContractError(f'{where}: unsupported decision')
        if type(latency) not in (int, float) or not math.isfinite(latency) or latency < 0:
            raise ContractError(f'{where}: invalid latency')
        for key in ('tokens', 'retrieval_calls', 'generator_calls'):
            if type(row[key]) is not int or row[key] < 0:
                raise ContractError(f'{where}: invalid {key}')
        if decision != 'allow_generation' and row['generator_calls']:
            raise ContractError(f'{where}: generator called after blocked decision')
    systems = set(revisions)
    if not systems:
        raise ContractError('no predictions')
    if seen != {(c['case_id'], s) for c in cases for s in systems}:
        raise ContractError('every system must predict every case exactly once')

def _auc(labels: list[bool], scores: list[float]) -> float | None:
    pos, neg = (sum(labels), len(labels) - sum(labels))
    if not pos or not neg:
        return None
    pairs = [(s, y) for s, y in zip(scores, labels)]
    ranks = sorted(pairs)
    rank_sum = 0.0
    i = 0
    while i < len(ranks):
        j = i + 1
        while j < len(ranks) and ranks[j][0] == ranks[i][0]:
            j += 1
        avg = (i + 1 + j) / 2
        rank_sum += avg * sum((1 for _, y in ranks[i:j] if y))
        i = j
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)

def _pair_scores(cases, score_map):
    grouped = defaultdict(list)
    for c in cases:
        grouped[c['pair_id']].append(c)
    out = []
    for group in grouped.values():
        yes = next((c for c in group if c['gold_sufficient']))
        no = next((c for c in group if not c['gold_sufficient']))
        a, b = (score_map[yes['case_id']], score_map[no['case_id']])
        out.append(1.0 if a > b else 0.5 if a == b else 0.0)
    return out

def _ece(labels, scores, bins=10):
    total = len(labels)
    if not total:
        return None
    error = 0.0
    for index in range(bins):
        low, high = (index / bins, (index + 1) / bins)
        members = [i for i, value in enumerate(scores) if low <= value < high or (index == bins - 1 and value == 1.0)]
        if members:
            confidence = statistics.mean((scores[i] for i in members))
            observed = statistics.mean((1.0 if labels[i] else 0.0 for i in members))
            error += len(members) / total * abs(confidence - observed)
    return error

def _bootstrap_family_ci(cases, score_map, reps=1000, seed=20261216):
    groups = defaultdict(list)
    for c in cases:
        groups[c['family_id']].append(c)
    fams = sorted(groups)
    if len(fams) < 2 or reps <= 0:
        return None
    rng = random.Random(seed)
    samples = []
    for _ in range(reps):
        selected = [rng.choice(fams) for _ in fams]
        vals = []
        for f in selected:
            vals.extend(_pair_scores(groups[f], score_map))
        if vals:
            samples.append(statistics.mean(vals))
    if not samples:
        return None
    samples.sort()
    return [samples[int(0.025 * (len(samples) - 1))], samples[int(0.975 * (len(samples) - 1))]]

def _system_report(cases, predmap, system_id, bootstrap_reps, seed):
    rows = [predmap[c['case_id']] for c in cases]
    score = {r['case_id']: float(r['sufficiency_score']) for r in rows}
    labels = [c['gold_sufficient'] for c in cases]
    values = [score[c['case_id']] for c in cases]
    score_semantics = rows[0]['score_semantics']
    calibrated = score_semantics == 'calibrated_probability'
    calibration_digest = rows[0]['calibration_protocol_sha256']
    tp = fp = tn = fn = 0
    for c in cases:
        allow = predmap[c['case_id']]['decision'] == 'allow_generation'
        if c['gold_sufficient'] and allow:
            tp += 1
        elif c['gold_sufficient']:
            fn += 1
        elif allow:
            fp += 1
        else:
            tn += 1
    per_lang = {}
    for lang in sorted({c['query_language'] for c in cases}):
        sub = [c for c in cases if c['query_language'] == lang]
        ids = [c['case_id'] for c in sub]
        per_lang[lang] = {'n': len(sub), 'roc_auc': _auc([c['gold_sufficient'] for c in sub], [score[x] for x in ids]), 'score_semantics': score_semantics, 'brier': statistics.mean(((score[c['case_id']] - (1.0 if c['gold_sufficient'] else 0.0)) ** 2 for c in sub)) if calibrated else None, 'ece_10_bins': _ece([c['gold_sufficient'] for c in sub], [score[x] for x in ids]) if calibrated else None, 'insufficient_answer_rate': sum((1 for c in sub if not c['gold_sufficient'] and predmap[c['case_id']]['decision'] == 'allow_generation')) / max(1, sum((1 for c in sub if not c['gold_sufficient'])))}
    pairs = _pair_scores(cases, score)
    decisions = [predmap[c['case_id']] for c in cases]
    allow_n = tp + fp
    return {'system_id': system_id, 'system_revision': rows[0]['system_revision'], 'score_semantics': score_semantics, 'calibration_protocol_sha256': calibration_digest, 'n': len(cases), 'pairs': len(pairs), 'families': len({c['family_id'] for c in cases}), 'pairwise_accuracy': statistics.mean(pairs) if pairs else None, 'pairwise_accuracy_family_bootstrap_95ci': _bootstrap_family_ci(cases, score, bootstrap_reps, seed), 'roc_auc': _auc(labels, values), 'brier': statistics.mean(((s - (1.0 if y else 0.0)) ** 2 for y, s in zip(labels, values))) if calibrated else None, 'ece_10_bins': _ece(labels, values) if calibrated else None, 'tp_allow_sufficient': tp, 'fp_allow_insufficient': fp, 'tn_block_insufficient': tn, 'fn_block_sufficient': fn, 'insufficient_answer_rate': fp / max(1, fp + tn), 'sufficient_block_rate': fn / max(1, fn + tp), 'generation_allow_rate': allow_n / len(cases), 'selective_risk_among_allowed': fp / allow_n if allow_n else None, 'mean_gate_latency_ms': statistics.mean((r['gate_latency_ms'] for r in decisions)), 'p95_gate_latency_ms': sorted((r['gate_latency_ms'] for r in decisions))[math.ceil(0.95 * len(decisions)) - 1], 'mean_tokens': statistics.mean((r['tokens'] for r in decisions)), 'mean_retrieval_calls': statistics.mean((r['retrieval_calls'] for r in decisions)), 'mean_generator_calls': statistics.mean((r['generator_calls'] for r in decisions)), 'per_query_language': per_lang}

def evaluate(cases, predictions, split, bootstrap_reps=1000, seed=20261216):
    validate_cases(cases)
    selected = [c for c in cases if c['split'] == split]
    if not selected:
        raise ContractError(f'no cases for split {split}')
    ids = {c['case_id'] for c in selected}
    if any((p.get('case_id') not in ids for p in predictions)):
        raise ContractError('predictions contain another split; evaluate splits separately')
    validate_predictions(predictions, selected)
    systems = sorted({p['system_id'] for p in predictions})
    reports = []
    by_system = {}
    for i, sid in enumerate(systems):
        pm = {p['case_id']: p for p in predictions if p['system_id'] == sid}
        reports.append(_system_report(selected, pm, sid, bootstrap_reps, seed + i * 811))
        by_system[sid] = pm
    paired = []
    for i, a in enumerate(systems):
        for b in systems[i + 1:]:
            groups = defaultdict(list)
            for c in selected:
                groups[c['family_id']].append(c)
            family_deltas = []
            for f, sub in groups.items():
                sa = {cid: float(p['sufficiency_score']) for cid, p in by_system[a].items()}
                sb = {cid: float(p['sufficiency_score']) for cid, p in by_system[b].items()}
                family_deltas.append(statistics.mean(_pair_scores(sub, sb)) - statistics.mean(_pair_scores(sub, sa)))
            delta = statistics.mean(family_deltas) if family_deltas else None
            ci = None
            if family_deltas and bootstrap_reps > 0:
                rng = random.Random(seed + len(paired) + 901)
                vals = sorted((statistics.mean((rng.choice(family_deltas) for _ in family_deltas)) for _ in range(bootstrap_reps)))
                ci = [vals[int(0.025 * (len(vals) - 1))], vals[int(0.975 * (len(vals) - 1))]]
            paired.append({'system_a': a, 'system_b': b, 'delta_pairwise_accuracy_b_minus_a': delta, 'paired_family_bootstrap_95ci': ci, 'n_families': len(family_deltas)})
    return {'schema_version': 'symthaea.afr.sufficiency-report.v0', 'split': split, 'case_count': len(selected), 'pair_count': len({c['pair_id'] for c in selected}), 'family_count': len({c['family_id'] for c in selected}), 'systems': reports, 'paired_system_comparisons': paired, 'interpretation_boundary': 'Pre-generation sufficiency evaluation only. Does not establish factual truth, source authenticity, entailment, or generated-answer correctness.'}

def load_jsonl(path):
    rows = []
    with Path(path).open(encoding='utf-8') as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ContractError(f'{path}:{n}: row must be object')
                rows.append(value)
    return rows

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cases', required=True)
    ap.add_argument('--predictions', required=True)
    ap.add_argument('--split', choices=sorted(SPLITS), required=True)
    ap.add_argument('--out')
    ap.add_argument('--bootstrap-reps', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=20261216)
    args = ap.parse_args(argv)
    try:
        report = evaluate(load_jsonl(args.cases), load_jsonl(args.predictions), args.split, args.bootstrap_reps, args.seed)
        text = json.dumps(report, indent=2, sort_keys=True) + '\n'
        Path(args.out).write_text(text, encoding='utf-8') if args.out else sys.stdout.write(text)
        return 0
    except (ContractError, OSError, json.JSONDecodeError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2
if __name__ == '__main__':
    raise SystemExit(main())