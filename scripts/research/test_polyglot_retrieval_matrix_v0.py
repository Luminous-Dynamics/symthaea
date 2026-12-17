import copy
import hashlib
import importlib.util
import unittest
from pathlib import Path

MODULE_PATH = Path(__file__).with_name("polyglot_retrieval_matrix_v0.py")
spec = importlib.util.spec_from_file_location("polyglot_retrieval_matrix_v0", MODULE_PATH)
mod = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(mod)


def h(value):
    return hashlib.sha256(value.encode()).hexdigest()


def source(source_id, language, root, grade=3, critical=True, origin="native"):
    return {
        "source_id": source_id,
        "source_root_sha256": h(root),
        "language": language,
        "relevance_grade": grade,
        "answer_critical": critical,
        "origin_kind": origin,
    }


def adjudication():
    return {"status": "human_adjudicated", "reviewer_count": 2, "protocol_sha256": h("annotation-protocol-v1")}


def case(case_id, family, query_lang, gold_sources, *, split="development", construction="native_origin",
         group=None, dimension="none", query_semantics=None, bundle=None, evidence_equivalence=None,
         equivalence="not_applicable", query_mode="monolingual", query_languages=None, domain="public-info"):
    return {
        "schema_version": mod.CASE_SCHEMA,
        "case_id": case_id,
        "semantic_family_id": family,
        "split": split,
        "construction": construction,
        "contrast_group_id": group,
        "contrast_dimension": dimension,
        "query_language": query_lang,
        "query_languages": sorted(query_languages or [query_lang]),
        "query_mode": query_mode,
        "query_semantics_id": query_semantics or family + "-question",
        "evidence_bundle_id": bundle,
        "evidence_equivalence_id": evidence_equivalence,
        "equivalence_status": equivalence,
        "domain": domain,
        "gold_sources": gold_sources,
        "adjudication": adjudication(),
    }


def result(case_id, retrieved, *, system="polyglot", revision="commit-1", run="run-1"):
    return {
        "schema_version": mod.RESULT_SCHEMA,
        "run_id": run,
        "system_id": system,
        "system_revision": revision,
        "corpus_revision": "corpus-commit-1",
        "index_revision": "index-commit-1",
        "budget_profile_sha256": h("budget-profile-v1"),
        "budget_max_results": 10,
        "budget_max_evidence_tokens": 4096,
        "budget_max_retrieval_calls": 3,
        "budget_max_latency_ms": 1000,
        "case_id": case_id,
        "retrieved": retrieved,
        "retrieval_latency_ms": 4.0,
        "evidence_tokens": 120,
        "retrieval_calls": 1,
    }


def item(source_id, language, root, rank, score=1.0):
    return {
        "source_id": source_id,
        "source_root_sha256": h(root),
        "language": language,
        "rank": rank,
        "score": score,
    }


def fixtures():
    en_gold = [source("native-zu", "zu", "root-q1", 3, True)]
    q_en = case("q-en", "family-q", "en", en_gold, construction="query_language_swap",
                group="query-swap-1", dimension="query_language", query_semantics="sem-q1", bundle="bundle-q1")
    q_zu = case("q-zu", "family-q", "zu", copy.deepcopy(en_gold), construction="query_language_swap",
                group="query-swap-1", dimension="query_language", query_semantics="sem-q1", bundle="bundle-q1")
    e_en = case("e-en", "family-e", "en", [source("doc-en", "en", "root-en", 3, True)],
                construction="evidence_language_swap", group="evidence-swap-1", dimension="evidence_language",
                query_semantics="sem-e1", evidence_equivalence="equiv-e1", equivalence="human_adjudicated")
    e_zu = case("e-zu", "family-e", "en", [source("doc-zu", "zu", "root-zu", 3, True)],
                construction="evidence_language_swap", group="evidence-swap-1", dimension="evidence_language",
                query_semantics="sem-e1", evidence_equivalence="equiv-e1", equivalence="human_adjudicated")
    cases = [q_en, q_zu, e_en, e_zu]
    results = []
    for c in cases:
        gold = c["gold_sources"][0]
        results.append(result(c["case_id"], [item(gold["source_id"], gold["language"],
                                                      "root-q1" if gold["source_id"] == "native-zu" else ("root-en" if gold["source_id"] == "doc-en" else "root-zu"), 1)]))
    return cases, results


class PolyglotRetrievalMatrixTests(unittest.TestCase):
    def test_query_and_evidence_language_contrasts_validate(self):
        cases, _ = fixtures()
        mod.validate_cases(cases)

    def test_metrics_report_critical_source_and_root_recall(self):
        cases, results = fixtures()
        report = mod.evaluate(cases, results, split="development", ks=[1, 2], bootstrap_reps=50)
        system = report["systems"][0]
        self.assertEqual(system["overall"]["critical_source_recall@1"], 1.0)
        self.assertEqual(system["overall"]["critical_root_recall@1"], 1.0)
        self.assertEqual(system["overall"]["ndcg@1"], 1.0)

    def test_query_language_swap_uses_identical_evidence(self):
        cases, _ = fixtures()
        cases[1]["gold_sources"][0]["source_id"] = "different-source"
        with self.assertRaises(mod.ContractError):
            mod.validate_cases(cases)

    def test_query_language_swap_requires_same_bundle(self):
        cases, _ = fixtures()
        cases[1]["evidence_bundle_id"] = "other-bundle"
        with self.assertRaises(mod.ContractError):
            mod.validate_cases(cases)

    def test_query_language_swap_requires_semantic_identity(self):
        cases, _ = fixtures()
        cases[1]["query_semantics_id"] = "different-question"
        with self.assertRaises(mod.ContractError):
            mod.validate_cases(cases)

    def test_evidence_language_swap_requires_human_adjudication(self):
        cases, _ = fixtures()
        cases[3]["equivalence_status"] = "machine_translated_unreviewed"
        with self.assertRaises(mod.ContractError):
            mod.validate_cases(cases)

    def test_evidence_language_swap_requires_language_variation(self):
        cases, _ = fixtures()
        cases[3]["gold_sources"][0]["language"] = "en"
        with self.assertRaises(mod.ContractError):
            mod.validate_cases(cases)

    def test_family_leakage_across_splits_rejected(self):
        cases, _ = fixtures()
        cases[1]["split"] = "qualification"
        with self.assertRaises(mod.ContractError):
            mod.validate_cases(cases)

    def test_source_root_leakage_across_splits_rejected(self):
        cases, _ = fixtures()
        cases.append(case("leak", "family-leak", "en", [source("root-copy", "en", "root-en")], split="qualification"))
        with self.assertRaises(mod.ContractError):
            mod.validate_cases(cases)

    def test_minimum_two_adjudicators_required(self):
        cases, _ = fixtures()
        cases[0]["adjudication"]["reviewer_count"] = 1
        with self.assertRaises(mod.ContractError):
            mod.validate_cases(cases)

    def test_adjudication_protocol_digest_required(self):
        cases, _ = fixtures()
        cases[0]["adjudication"]["protocol_sha256"] = "nope"
        with self.assertRaises(mod.ContractError):
            mod.validate_cases(cases)

    def test_code_switched_requires_multiple_query_languages(self):
        cases, _ = fixtures()
        cases.append(case("code-switch", "family-code", "en", [source("code-src", "zu", "code-root")],
                          construction="code_switched_query", query_mode="code_switched", query_languages=["en"]))
        with self.assertRaises(mod.ContractError):
            mod.validate_cases(cases)

    def test_duplicate_case_id_rejected(self):
        cases, _ = fixtures()
        cases.append(copy.deepcopy(cases[0]))
        with self.assertRaises(mod.ContractError):
            mod.validate_cases(cases)

    def test_duplicate_retrieved_source_id_rejected(self):
        cases, results = fixtures()
        results[0]["retrieved"].append(copy.deepcopy(results[0]["retrieved"][0]))
        with self.assertRaises(mod.ContractError):
            mod.validate_results(results, cases)

    def test_rank_sequence_must_be_contiguous(self):
        cases, results = fixtures()
        results[0]["retrieved"][0]["rank"] = 2
        with self.assertRaises(mod.ContractError):
            mod.validate_results(results, cases)

    def test_source_identity_cannot_change_root_or_language(self):
        cases, results = fixtures()
        results[1]["retrieved"][0]["source_root_sha256"] = h("wrong-root")
        with self.assertRaises(mod.ContractError):
            mod.validate_results(results, cases)

    def test_missing_case_result_rejected(self):
        cases, results = fixtures()
        with self.assertRaises(mod.ContractError):
            mod.validate_results(results[:-1], cases)

    def test_result_from_other_split_rejected(self):
        cases, results = fixtures()
        results[0]["case_id"] = "unknown-qualification-case"
        with self.assertRaises(mod.ContractError):
            mod.evaluate(cases, results, split="development", ks=[1], bootstrap_reps=10)

    def test_empty_retrieval_result_is_valid_and_zeroes_recall(self):
        cases, results = fixtures()
        results[0]["retrieved"] = []
        mod.validate_results(results, cases)
        report = mod.evaluate(cases, results, split="development", ks=[1], bootstrap_reps=10)
        self.assertEqual(report["systems"][0]["overall"]["critical_source_recall@1"], 0.75)

    def test_duplicate_root_rate_detected(self):
        cases, results = fixtures()
        results[0]["retrieved"].append(item("mirror-zu", "zu", "root-q1", 2))
        metrics = mod._case_metrics(cases[0], results[0], 2)
        self.assertEqual(metrics["unique_root_fraction"], 0.5)
        self.assertEqual(metrics["duplicate_root_rate"], 0.5)

    def test_non_query_language_critical_recall(self):
        cases, results = fixtures()
        metrics = mod._case_metrics(cases[0], results[0], 1)
        self.assertEqual(metrics["non_query_language_critical_recall"], 1.0)
        metrics_same = mod._case_metrics(cases[1], results[1], 1)
        self.assertIsNone(metrics_same["non_query_language_critical_recall"])

    def test_per_critical_evidence_language_uses_language_specific_gold_denominator(self):
        cases, results = fixtures()
        english_case_result = next(row for row in results if row["case_id"] == "e-en")
        english_case_result["retrieved"] = [item("doc-zu", "zu", "root-zu", 1)]
        report = mod.evaluate(cases, results, split="development", ks=[1], bootstrap_reps=20)
        per_language = report["systems"][0]["per_critical_evidence_language"]
        self.assertEqual(per_language["en"]["critical_source_recall@1"], 0.0)
        self.assertEqual(per_language["zu"]["critical_source_recall@1"], 1.0)

    def test_source_identity_is_canonical_across_systems(self):
        cases, results = fixtures()
        baseline = [{**row, "system_id": "second-system", "system_revision": "revision-2", "run_id": "run-2"} for row in results]
        baseline[0]["retrieved"] = [item("native-zu", "en", "wrong-root", 1)]
        with self.assertRaises(mod.ContractError):
            mod.validate_results(results + baseline, cases)

    def test_answer_critical_source_must_have_positive_relevance(self):
        cases, _ = fixtures()
        cases[0]["gold_sources"][0]["relevance_grade"] = 0
        with self.assertRaises(mod.ContractError):
            mod.validate_cases(cases)

    def test_query_evidence_language_cell_and_worst_language_metrics_reported(self):
        cases, results = fixtures()
        report = mod.evaluate(cases, results, split="development", ks=[1], bootstrap_reps=20)
        system = report["systems"][0]
        self.assertEqual(system["per_query_evidence_language"]["en"]["zu"]["critical_root_recall@1"], 1.0)
        self.assertEqual(system["per_query_evidence_language"]["en"]["en"]["critical_root_recall@1"], 1.0)
        self.assertEqual(system["overall"]["worst_query_language_critical_root_recall@1"], 1.0)
        self.assertEqual(system["overall"]["worst_critical_evidence_language_root_recall@1"], 1.0)

    def test_paired_system_comparison_is_reported(self):
        cases, results = fixtures()
        baseline = []
        for row in results:
            baseline.append({**row, "system_id": "english-pivot", "system_revision": "baseline-1",
                             "run_id": "baseline-run", "retrieved": []})
        report = mod.evaluate(cases, results + baseline, split="development", ks=[1], bootstrap_reps=20)
        self.assertEqual(len(report["paired_system_comparisons"]), 1)
        self.assertGreater(report["paired_system_comparisons"][0]["candidate_minus_baseline"], 0)

    def test_revisions_must_be_constant_per_system(self):
        cases, results = fixtures()
        results[1]["index_revision"] = "changed-index"
        with self.assertRaises(mod.ContractError):
            mod.validate_results(results, cases)

    def test_unreviewed_source_annotation_rejected(self):
        cases, _ = fixtures()
        cases[0]["adjudication"]["status"] = "model_generated"
        with self.assertRaises(mod.ContractError):
            mod.validate_cases(cases)

    def test_small_sample_does_not_emit_inferential_ci(self):
        cases, results = fixtures()
        report = mod.evaluate(cases, results, split="development", ks=[1], bootstrap_reps=100, min_independent_clusters=30)
        system = report["systems"][0]
        self.assertFalse(system["inference_eligible"])
        self.assertIsNone(system["overall"]["critical_root_recall@1_family_source_cluster_bootstrap_95ci"])

    def test_minimum_cluster_threshold_is_validated(self):
        cases, results = fixtures()
        with self.assertRaises(mod.ContractError):
            mod.evaluate(cases, results, split="development", min_independent_clusters=1)

    def test_language_coverage_and_alignment_are_distinct_metrics(self):
        cases, results = fixtures()
        metrics = mod._case_metrics(cases[0], results[0], 1)
        self.assertEqual(metrics["critical_evidence_language_coverage"], 1.0)
        self.assertEqual(metrics["query_language_alignment"], 0.0)

    def test_query_language_alignment_does_not_imply_relevance(self):
        cases, results = fixtures()
        results[0]["retrieved"] = [item("same-language-distractor", "en", "distractor-root", 1)]
        metrics = mod._case_metrics(cases[0], results[0], 1)
        self.assertEqual(metrics["query_language_alignment"], 1.0)
        self.assertEqual(metrics["critical_root_recall"], 0.0)

    def test_systems_must_share_corpus_snapshot(self):
        cases, results = fixtures()
        baseline = [{**row, "system_id": "baseline", "system_revision": "b1", "run_id": "run-b"} for row in results]
        baseline[0]["corpus_revision"] = "different-corpus"
        with self.assertRaises(mod.ContractError):
            mod.validate_results(results + baseline, cases)

    def test_systems_must_share_budget_profile(self):
        cases, results = fixtures()
        baseline = [{**row, "system_id": "baseline", "system_revision": "b1", "run_id": "run-b"} for row in results]
        baseline[0]["budget_profile_sha256"] = h("different-budget")
        with self.assertRaises(mod.ContractError):
            mod.validate_results(results + baseline, cases)

    def test_retrieval_cost_must_fit_budget(self):
        cases, results = fixtures()
        results[0]["evidence_tokens"] = 4097
        with self.assertRaises(mod.ContractError):
            mod.validate_results(results, cases)

    def test_return_count_must_fit_budget(self):
        cases, results = fixtures()
        results[0]["budget_max_results"] = 0
        with self.assertRaises(mod.ContractError):
            mod.validate_results(results, cases)


if __name__ == "__main__":
    unittest.main()