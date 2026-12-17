# SPDX-License-Identifier: AGPL-3.0-or-later
import unittest
import shared_grammar_reference as bench


class SharedGrammarReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.candidates = bench.enumerate_expressions(2)

    def test_common_grammar_has_compression_advantage(self):
        worlds = tuple(
            bench.task_from_world(world)
            for world in bench.fixtures()["common"]
            if world.split == "train"
        )
        result = bench.infer_shared_grammar(worlds, self.candidates)
        self.assertEqual(result["status"], "shared_grammar_compression_advantage")
        self.assertEqual(result["selected_grammars"], [["add", "mul"]])
        self.assertGreater(result["description_savings"], 0)

    def test_heterogeneous_worlds_do_not_force_false_shared_win(self):
        worlds = tuple(
            bench.task_from_world(world)
            for world in bench.fixtures()["heterogeneous"]
            if world.split == "train"
        )
        result = bench.infer_shared_grammar(worlds, self.candidates)
        self.assertEqual(result["status"], "no_shared_grammar_advantage")
        self.assertAlmostEqual(result["description_savings"], 0.0)

    def test_nonidentifiable_world_is_not_forced_to_singleton(self):
        worlds = tuple(
            bench.task_from_world(world)
            for world in bench.fixtures()["non_identifiable"]
            if world.split == "train"
        )
        result = bench.infer_shared_grammar(worlds, self.candidates)
        self.assertEqual(result["status"], "non_identifiable")
        self.assertIn("world-ambiguous", result["ambiguous_worlds"])

    def test_public_task_payload_does_not_include_truth_ast(self):
        world = bench.fixtures()["common"][0]
        payload = bench.public_task(bench.task_from_world(world))
        self.assertNotIn("truth", payload)
        self.assertIn("outputs", payload)

    def test_result_digest_is_deterministic(self):
        result_a = bench.run_suite(2)
        result_b = bench.run_suite(2)
        self.assertEqual(bench.digest_json(result_a), bench.digest_json(result_b))

    def test_heldout_composition_uses_learned_grammar_without_training_leakage(self):
        suite = bench.run_suite(2)
        heldout = suite["fixtures"]["common"]["heldout_compositions"]
        self.assertEqual(len(heldout), 1)
        self.assertEqual(heldout[0]["status"], "heldout_composition_recovered")
        self.assertNotIn("truth", heldout[0]["support_public_task"])

    def test_grammar_induction_rejects_validation_worlds_as_training_input(self):
        with self.assertRaises(ValueError):
            tasks = tuple(
                bench.task_from_world(world)
                for world in bench.fixtures()["common"]
            )
            bench.infer_shared_grammar(tasks, self.candidates)

    def test_max_depth_is_bounded(self):
        with self.assertRaises(ValueError):
            bench.enumerate_expressions(3)

    def test_world_order_does_not_change_grammar_selection(self):
        worlds = tuple(
            bench.task_from_world(world)
            for world in bench.fixtures()["common"]
            if world.split == "train"
        )
        forward = bench.infer_shared_grammar(worlds, self.candidates)
        reverse = bench.infer_shared_grammar(tuple(reversed(worlds)), self.candidates)
        self.assertEqual(forward["selected_grammars"], reverse["selected_grammars"])
        self.assertEqual(forward["description_savings"], reverse["description_savings"])

    def test_variable_relabeling_preserves_shared_grammar(self):
        def swap(expr):
            if expr[0] == "var":
                return ("var", "y" if expr[1] == "x" else "x")
            if expr[0] == "const":
                return expr
            if expr[0] in ("neg", "abs"):
                return (expr[0], swap(expr[1]))
            return (expr[0], swap(expr[1]), swap(expr[2]))

        worlds = tuple(w for w in bench.fixtures()["common"] if w.split == "train")
        relabeled_worlds = tuple(
            bench.World(
                world_id=w.world_id,
                split=w.split,
                truth=swap(w.truth),
                train_points=tuple((y, x) for x, y in w.train_points),
            )
            for w in worlds
        )
        original = bench.infer_shared_grammar(
            tuple(bench.task_from_world(w) for w in worlds), self.candidates
        )
        transformed = bench.infer_shared_grammar(
            tuple(bench.task_from_world(w) for w in relabeled_worlds), self.candidates
        )
        self.assertEqual(original["selected_grammars"], transformed["selected_grammars"])
        self.assertEqual(original["description_savings"], transformed["description_savings"])

    def test_candidate_support_failure_is_explicit(self):
        deeper_than_support = (
            "add",
            ("mul", ("mul", ("var", "x"), ("var", "y")), ("var", "x")),
            ("var", "y"),
        )
        world = bench.World("world-too-deep", "train", deeper_than_support)
        result = bench.infer_shared_grammar((bench.task_from_world(world),), self.candidates)
        self.assertEqual(result["status"], "candidate_support_failure")

    def test_enumerator_respects_declared_ast_depth(self):
        def depth(expr):
            if expr[0] in ("var", "const"):
                return 0
            if expr[0] in ("neg", "abs"):
                return 1 + depth(expr[1])
            return 1 + max(depth(expr[1]), depth(expr[2]))

        for limit in range(3):
            self.assertLessEqual(max(depth(e) for e in bench.enumerate_expressions(limit)), limit)

    def test_enumerator_known_count_is_frozen(self):
        self.assertEqual(len(self.candidates), 2165)

    def test_inference_input_has_no_evaluator_truth_field(self):
        world = bench.fixtures()["common"][0]
        task = bench.task_from_world(world)
        self.assertFalse(hasattr(task, "truth"))
        self.assertEqual(
            set(task.__dataclass_fields__), {"world_id", "split", "points", "outputs"}
        )
        payload = bench.public_task(task)
        self.assertEqual(set(payload), {"world_id", "split", "inputs", "outputs"})

    def test_ambiguous_minimum_grammar_is_not_arbitrarily_used_for_holdout(self):
        original = bench.infer_shared_grammar

        def ambiguous(*_args, **_kwargs):
            return {
                "status": "ambiguous_minimum_grammar",
                "selected_grammars": [["add"], ["mul"]],
            }

        try:
            bench.infer_shared_grammar = ambiguous
            suite = bench.run_suite(2)
        finally:
            bench.infer_shared_grammar = original
        common = suite["fixtures"]["common"]
        self.assertEqual(common["heldout_compositions"], [])
        self.assertEqual(
            common["heldout_evaluation_status"], "skipped_ambiguous_grammar"
        )


if __name__ == "__main__":
    unittest.main()
