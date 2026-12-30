import json
import math
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sobol_lab import GFunction, Ishigami, Linear, saltelli_design, sample_uniform, sobol_analyze
from sobol_lab.core import _first_primes, _percentile, _radical_inverse
from sobol_lab.models import get_model

ROOT = Path(__file__).resolve().parents[1]


class TestSampling(unittest.TestCase):
    def test_sample_uniform_within_bounds(self):
        rows = sample_uniform(200, [(-1, 2), (10, 11)], seed=1)
        self.assertEqual(len(rows), 200)
        for x, y in rows:
            self.assertTrue(-1 <= x <= 2)
            self.assertTrue(10 <= y <= 11)

    def test_sample_uniform_reproducible(self):
        self.assertEqual(sample_uniform(5, [(0, 1)], seed=7),
                         sample_uniform(5, [(0, 1)], seed=7))

    def test_sample_uniform_rejects_bad_bounds(self):
        with self.assertRaises(ValueError):
            sample_uniform(5, [(1, 1)])
        with self.assertRaises(ValueError):
            sample_uniform(5, [])

    def test_first_primes(self):
        self.assertEqual(_first_primes(6), [2, 3, 5, 7, 11, 13])

    def test_radical_inverse(self):
        # Van der Corput sequence in base 2: 1/2, 1/4, 3/4, 1/8, ...
        self.assertAlmostEqual(_radical_inverse(1, 2), 0.5)
        self.assertAlmostEqual(_radical_inverse(2, 2), 0.25)
        self.assertAlmostEqual(_radical_inverse(3, 2), 0.75)
        self.assertAlmostEqual(_radical_inverse(4, 2), 0.125)
        self.assertAlmostEqual(_radical_inverse(1, 3), 1 / 3)

    def test_design_shapes_and_counts(self):
        design = saltelli_design(64, [(0, 1)] * 3, seed=3)
        self.assertEqual((design.n, design.d), (64, 3))
        self.assertEqual(len(design.ab), 3)
        self.assertEqual(design.ba, [])
        self.assertEqual(design.n_evaluations, 64 * 5)

    def test_design_second_order_counts(self):
        design = saltelli_design(64, [(0, 1)] * 3, seed=3, second_order=True)
        self.assertEqual(len(design.ba), 3)
        self.assertEqual(design.n_evaluations, 64 * 8)

    def test_design_ab_columns(self):
        design = saltelli_design(32, [(0, 1), (0, 1)], seed=5)
        for r in range(32):
            # AB0 takes column 0 from B, column 1 from A.
            self.assertEqual(design.ab[0][r][0], design.b[r][0])
            self.assertEqual(design.ab[0][r][1], design.a[r][1])
            self.assertEqual(design.ab[1][r][0], design.a[r][0])
            self.assertEqual(design.ab[1][r][1], design.b[r][1])

    def test_design_reproducible_and_seed_sensitive(self):
        d1 = saltelli_design(16, [(0, 1)], seed=9)
        d2 = saltelli_design(16, [(0, 1)], seed=9)
        d3 = saltelli_design(16, [(0, 1)], seed=10)
        self.assertEqual(d1.a, d2.a)
        self.assertNotEqual(d1.a, d3.a)

    def test_design_rejects_bad_sampling(self):
        with self.assertRaises(ValueError):
            saltelli_design(16, [(0, 1)], sampling="lhs")

    def test_percentile(self):
        xs = [0.0, 1.0, 2.0, 3.0, 4.0]
        self.assertAlmostEqual(_percentile(xs, 0.0), 0.0)
        self.assertAlmostEqual(_percentile(xs, 0.5), 2.0)
        self.assertAlmostEqual(_percentile(xs, 1.0), 4.0)
        self.assertAlmostEqual(_percentile(xs, 0.25), 1.0)


class TestAnalyticModels(unittest.TestCase):
    def test_ishigami_analytic_known_values(self):
        exact = Ishigami().analytic()
        for got, want in zip(exact["s1"], [0.3139, 0.4424, 0.0]):
            self.assertAlmostEqual(got, want, places=3)
        for got, want in zip(exact["st"], [0.5576, 0.4424, 0.2437]):
            self.assertAlmostEqual(got, want, places=3)
        self.assertAlmostEqual(exact["s2"][(0, 2)], 0.2437, places=3)
        self.assertAlmostEqual(exact["variance"], 13.8446, places=3)

    def test_ishigami_s1_plus_s13_equals_st1(self):
        exact = Ishigami().analytic()
        self.assertAlmostEqual(exact["s1"][0] + exact["s2"][(0, 2)], exact["st"][0])
        self.assertAlmostEqual(sum(exact["s1"]) + exact["s2"][(0, 2)], 1.0)

    def test_linear_analytic(self):
        exact = Linear((3, 2, 1, 0.5)).analytic()
        total = 9 + 4 + 1 + 0.25
        self.assertAlmostEqual(exact["s1"][0], 9 / total)
        self.assertEqual(exact["s1"], exact["st"])
        self.assertAlmostEqual(sum(exact["s1"]), 1.0)
        self.assertAlmostEqual(exact["variance"], total / 12)

    def test_g_function_analytic(self):
        exact = GFunction().analytic()
        self.assertAlmostEqual(exact["s1"][0], 0.7162, places=3)
        self.assertAlmostEqual(exact["st"][0], 0.7871, places=3)
        self.assertTrue(all(s < 0.001 for s in exact["s1"][4:]))
        self.assertTrue(all(st >= s1 for s1, st in zip(exact["s1"], exact["st"])))

    def test_get_model_unknown(self):
        with self.assertRaises(ValueError):
            get_model("nope")


class TestSobolAnalyze(unittest.TestCase):
    def test_ishigami_estimates_close_to_exact(self):
        model = Ishigami()
        result = sobol_analyze(model, model.bounds, n=4096, seed=42,
                               second_order=True)
        exact = model.analytic()
        for i in range(3):
            self.assertAlmostEqual(result.s1[i], exact["s1"][i], delta=0.02)
            self.assertAlmostEqual(result.st[i], exact["st"][i], delta=0.02)
        self.assertAlmostEqual(result.s2[0][2], exact["s2"][(0, 2)], delta=0.03)
        self.assertAlmostEqual(result.s2[0][1], 0.0, delta=0.03)
        self.assertEqual(result.n_evaluations, 4096 * 8)
        self.assertEqual(result.ranking(), [0, 1, 2])

    def test_linear_additive_s1_equals_st(self):
        model = Linear()
        result = sobol_analyze(model, model.bounds, n=2048, seed=1)
        exact = model.analytic()
        for i in range(4):
            self.assertAlmostEqual(result.s1[i], exact["s1"][i], delta=0.02)
            self.assertAlmostEqual(result.st[i], exact["st"][i], delta=0.02)
        self.assertAlmostEqual(sum(result.s1), 1.0, delta=0.03)

    def test_g_function_dominant_input(self):
        model = GFunction()
        result = sobol_analyze(model, model.bounds, n=2048, seed=2)
        self.assertEqual(result.ranking()[0], 0)
        self.assertAlmostEqual(result.s1[0], model.analytic()["s1"][0], delta=0.03)
        self.assertTrue(all(abs(s) < 0.01 for s in result.s1[4:]))

    def test_single_input_gets_all_variance(self):
        result = sobol_analyze(lambda x: x[0] ** 2, [(0, 1)], n=1024, seed=4)
        self.assertAlmostEqual(result.s1[0], 1.0, delta=0.02)
        self.assertAlmostEqual(result.st[0], 1.0, delta=0.02)

    def test_irrelevant_input_near_zero(self):
        result = sobol_analyze(lambda x: x[0] + 2 * x[1],
                               [(0, 1), (0, 1), (0, 1)], n=2048, seed=6)
        self.assertAlmostEqual(result.s1[2], 0.0, delta=0.02)
        self.assertAlmostEqual(result.st[2], 0.0, delta=0.02)

    def test_random_sampling_also_works(self):
        model = Linear((1, 1))
        result = sobol_analyze(model, model.bounds, n=4096, seed=8,
                               sampling="random")
        self.assertAlmostEqual(result.s1[0], 0.5, delta=0.05)
        self.assertAlmostEqual(result.s1[1], 0.5, delta=0.05)

    def test_bootstrap_intervals_bracket_estimate(self):
        model = Ishigami()
        result = sobol_analyze(model, model.bounds, n=1024, seed=42,
                               bootstrap=100)
        self.assertIsNotNone(result.s1_ci)
        for i in range(3):
            lo, hi = result.s1_ci[i]
            self.assertLessEqual(lo, hi)
            lo, hi = result.st_ci[i]
            self.assertLessEqual(lo, hi)

    def test_constant_model_rejected(self):
        with self.assertRaises(ValueError):
            sobol_analyze(lambda x: 1.0, [(0, 1)], n=64, seed=0)

    def test_small_n_rejected(self):
        with self.assertRaises(ValueError):
            sobol_analyze(lambda x: x[0], [(0, 1)], n=4)

    def test_bad_confidence_rejected(self):
        with self.assertRaises(ValueError):
            sobol_analyze(lambda x: x[0], [(0, 1)], n=64, confidence=1.5)

    def test_to_dict_structure(self):
        model = Linear((2, 1))
        result = sobol_analyze(model, model.bounds, n=512, seed=3,
                               second_order=True, bootstrap=20)
        payload = result.to_dict(model.names)
        json.dumps(payload)  # must be JSON-serializable
        self.assertEqual(payload["parameters"][0]["name"], "x1")
        self.assertIn("s1_ci", payload["parameters"][0])
        self.assertIn("x1:x2", payload["s2"])


class TestCLI(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "sobol_lab", *args],
            cwd=ROOT, capture_output=True, text=True, timeout=120,
        )

    def test_demo(self):
        proc = self.run_cli("demo", "--n", "512", "--bootstrap", "20")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Ishigami", proc.stdout)
        self.assertIn("second-order", proc.stdout)

    def test_analyze_json(self):
        proc = self.run_cli("analyze", "--model", "linear", "--n", "512", "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(len(payload["parameters"]), 4)
        self.assertEqual(payload["n_evaluations"], 512 * 6)

    def test_models(self):
        proc = self.run_cli("models")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("ishigami", proc.stdout)
        self.assertIn("g-function", proc.stdout)

    def test_convergence(self):
        proc = self.run_cli("convergence", "--ns", "256,1024")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("max |error|", proc.stdout)

    def test_convergence_bad_ns(self):
        proc = self.run_cli("convergence", "--ns", "abc")
        self.assertEqual(proc.returncode, 2)


if __name__ == "__main__":
    unittest.main()
