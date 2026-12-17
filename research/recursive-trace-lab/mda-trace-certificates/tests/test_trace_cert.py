import random
import unittest
from fractions import Fraction as F

from trace_cert import (
    CertificateError, build_certificate, induced_problem, make_envelope,
    nested_first_moment, schur_hidden_block, trace_data,
    transient_power_witness, verify_envelope,
)


def problem(visible=(0, 1, 2, 3)):
    p = [
        [F(1, 2), F(1, 4), F(1, 8), F(1, 8)],
        [F(1, 4), F(1, 2), F(1, 8), F(1, 8)],
        [F(1, 8), F(1, 8), F(1, 2), F(1, 4)],
        [F(1, 8), F(1, 8), F(1, 4), F(1, 2)],
    ]
    return induced_problem(p, visible)


class TraceCertificateTests(unittest.TestCase):
    def certify(self, p):
        return make_envelope(p, build_certificate(p))

    def test_exact_trace_and_first_moment(self):
        p = {
            "schema_version": "mda.markov-trace-problem.v1",
            "transition": [
                ["1/2", "1/2", "0"],
                ["1/4", "1/2", "1/4"],
                ["0", "1/2", "1/2"],
            ],
            "visible": [0, 2],
        }
        result = verify_envelope(p, self.certify(p))
        self.assertEqual(result["trace_kernel"], [["3/4", "1/4"], ["1/4", "3/4"]])
        self.assertEqual(result["first_moment_kernel"], [["5/4", "3/4"], ["3/4", "5/4"]])
        self.assertEqual(result["expected_return_steps"], ["2", "2"])

    def test_certificate_mutation_rejected(self):
        p = problem((0, 2))
        envelope = self.certify(p)
        envelope["certificate"]["trace_kernel"][0][0] = "1"
        with self.assertRaisesRegex(CertificateError, "certificate digest"):
            verify_envelope(p, envelope)

    def test_singular_hidden_block_rejected(self):
        p = {
            "schema_version": "mda.markov-trace-problem.v1",
            "transition": [["1", "0"], ["0", "1"]],
            "visible": [0],
        }
        with self.assertRaisesRegex(CertificateError, "singular"):
            build_certificate(p)

    def test_nested_kernel_and_first_moment_compose(self):
        intermediate = problem((0, 2, 3))
        k, m, _ = trace_data(intermediate)
        nested_k, nested_m = nested_first_moment(k, m, [0, 1])
        direct_k, direct_m, direct_t = trace_data(problem((0, 2)))
        self.assertEqual(nested_k, direct_k)
        self.assertEqual(nested_m, direct_m)
        self.assertEqual([sum(row, F(0)) for row in nested_m], direct_t)

    def test_combined_hidden_transience_implies_intermediate_transience(self):
        # B = [[A,E],[C,D]]. Some rows have mass one, but hidden paths leak.
        b = [
            [F(0), F(1), F(0), F(0)],
            [F(0), F(0), F(1), F(0)],
            [F(1, 2), F(0), F(0), F(1, 2)],
            [F(0), F(1, 3), F(0), F(1, 3)],
        ]
        self.assertIsNotNone(transient_power_witness(b, 32))
        a = [row[:2] for row in b[:2]]
        e = [row[2:] for row in b[:2]]
        c = [row[:2] for row in b[2:]]
        d = [row[2:] for row in b[2:]]
        self.assertIsNotNone(transient_power_witness(a, 32))
        s = schur_hidden_block(a, e, c, d)
        self.assertIsNotNone(transient_power_witness(s, 32))
        self.assertTrue(all(x >= 0 for row in s for x in row))

    def test_seeded_random_transience_implication(self):
        rng = random.Random(20261217)
        for _ in range(40):
            n = rng.randint(3, 6)
            split = rng.randint(1, n - 1)
            b = [[F(0) for _ in range(n)] for _ in range(n)]
            for i in range(n - 1):
                loop = F(rng.randint(0, 2), 4)
                b[i][i] = loop
                b[i][i + 1] = 1 - loop
            loop = F(rng.randint(0, 2), 4)
            leak = F(rng.randint(1, 2), 4)
            if loop + leak > 1:
                leak = 1 - loop
            b[-1][-1] = loop
            b[-1][0] = 1 - loop - leak
            self.assertIsNotNone(transient_power_witness(b, 64))
            a = [row[:split] for row in b[:split]]
            e = [row[split:] for row in b[:split]]
            c = [row[:split] for row in b[split:]]
            d = [row[split:] for row in b[split:]]
            self.assertIsNotNone(transient_power_witness(a, 64))
            s = schur_hidden_block(a, e, c, d)
            self.assertIsNotNone(transient_power_witness(s, 64))


if __name__ == "__main__":
    unittest.main(verbosity=2)
