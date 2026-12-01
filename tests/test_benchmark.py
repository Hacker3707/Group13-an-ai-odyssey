import itertools
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from algorithms.backtracking import OriginalBacktrackingSolver
from algorithms.base_solver import BaseSolver, SolverResult
from algorithms.bwoa import BinaryWOASolver
from evaluation.benchmark import (
    RECORD_COLUMNS,
    AlgorithmSpec,
    compute_gap,
    default_algorithms,
    dp_reference,
    list_datasets,
    load_dataset,
    run_benchmark,
    run_solver,
    save_results,
    summarize,
    verify_result,
)
from knapsack.problem__0_1 import KnapsackInstance

DATASETS = Path(__file__).resolve().parents[1] / "data" / "datasets"
SMALL = DATASETS / "small_n10_uncorrelated.json"
MEDIUM = DATASETS / "medium_n20_strongly_correlated.json"


def brute_force(instance: KnapsackInstance) -> int:
    best = 0
    for bits in itertools.product((0, 1), repeat=instance.n):
        x = np.array(bits, dtype=np.int8)
        if instance.is_feasible(x):
            best = max(best, instance.value(x))
    return best


class InstanceSolver(BaseSolver):
    """Solver giả nhận KnapsackInstance, dùng để kiểm tra bộ chuyển đổi giao diện."""

    def solve(self, instance, timeout=None):
        return SolverResult("Dummy", 0, 0, [], 0.0, [0], {"evaluations": 1, "timed_out": False})


class TestGapAndReference(unittest.TestCase):
    def test_gap_formula(self):
        self.assertAlmostEqual(compute_gap(90, 100), 10.0)
        self.assertAlmostEqual(compute_gap(100, 100), 0.0)

    def test_gap_zero_reference(self):
        self.assertEqual(compute_gap(0, 0), 0.0)

    def test_gap_missing_reference(self):
        self.assertIsNone(compute_gap(10, None))

    def test_dp_reference_matches_dataset_optimum(self):
        for path in (SMALL, MEDIUM, DATASETS / "small_n10_weakly_correlated.json"):
            with self.subTest(dataset=path.name):
                data = load_dataset(path)
                instance = KnapsackInstance.from_dict(data)
                self.assertEqual(dp_reference(instance), data["optimal_value"])

    def test_dp_reference_matches_brute_force(self):
        rng = np.random.default_rng(7)
        for _ in range(20):
            n = int(rng.integers(1, 11))
            w = rng.integers(1, 20, n)
            v = rng.integers(0, 30, n)
            C = int(rng.integers(0, w.sum() + 1))
            instance = KnapsackInstance(w, v, C)
            self.assertEqual(dp_reference(instance), brute_force(instance))

    def test_dp_reference_zero_capacity(self):
        self.assertEqual(dp_reference(KnapsackInstance([2, 3], [5, 6], 0)), 0)


class TestRunSolverAdapter(unittest.TestCase):
    def setUp(self):
        self.data = load_dataset(SMALL)
        self.instance = KnapsackInstance.from_dict(self.data)

    def test_items_based_solver(self):
        result = run_solver(OriginalBacktrackingSolver(), self.data, self.instance, timeout=10)
        self.assertEqual(result.best_value, self.data["optimal_value"])

    def test_instance_based_solver(self):
        result = run_solver(BinaryWOASolver(seed=1), self.data, self.instance, timeout=10)
        self.assertIsInstance(result, SolverResult)

    def test_future_instance_signature(self):
        result = run_solver(InstanceSolver(), self.data, self.instance, timeout=1)
        self.assertEqual(result.algorithm_name, "Dummy")


class TestVerifyResult(unittest.TestCase):
    def setUp(self):
        self.instance = KnapsackInstance([2, 3, 4], [3, 4, 8], 6, ids=[10, 20, 30])

    def _result(self, ids, value, weight):
        return SolverResult("x", value, weight, ids, 0.0)

    def test_valid_result(self):
        self.assertTrue(verify_result(self._result([10, 30], 11, 6), self.instance))

    def test_overweight(self):
        self.assertFalse(verify_result(self._result([20, 30], 12, 7), self.instance))

    def test_wrong_value(self):
        self.assertFalse(verify_result(self._result([10, 30], 99, 6), self.instance))

    def test_unknown_id(self):
        self.assertFalse(verify_result(self._result([99], 0, 0), self.instance))

    def test_duplicate_id(self):
        self.assertFalse(verify_result(self._result([10, 10], 6, 4), self.instance))


class TestRunBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        algos = default_algorithms(population_size=10, max_iterations=20)
        cls.df, cls.histories = run_benchmark(
            [SMALL, MEDIUM], algorithms=algos, runs=3, timeout=10,
            keep_histories=True, verbose=False,
        )
        cls.summary = summarize(cls.df)

    def test_columns(self):
        self.assertEqual(list(self.df.columns), RECORD_COLUMNS)

    def test_run_counts(self):
        counts = self.df.groupby(["dataset", "algorithm"]).size()
        for dataset in ("small_n10_uncorrelated", "medium_n20_strongly_correlated"):
            self.assertEqual(counts[(dataset, "Original Backtracking")], 1)
            self.assertEqual(counts[(dataset, "Binary WOA")], 3)

    def test_all_results_feasible(self):
        self.assertTrue(self.df["feasible"].all())

    def test_reference_from_dataset(self):
        self.assertTrue((self.df["ref_source"] == "dataset").all())

    def test_backtracking_is_optimal(self):
        bt = self.df[self.df["algorithm"] == "Original Backtracking"]
        self.assertTrue(bt["is_optimal"].all())
        self.assertTrue((bt["gap_percent"] == 0).all())

    def test_gap_never_negative(self):
        self.assertTrue((self.df["gap_percent"] >= 0).all())

    def test_seeds_are_distinct_for_woa(self):
        woa = self.df[self.df["algorithm"] == "Binary WOA"]
        self.assertEqual(sorted(woa["seed"].tolist()), [0, 0, 1, 1, 2, 2])

    def test_histories_kept(self):
        self.assertIn(("small_n10_uncorrelated", "Binary WOA", 0), self.histories)

    def test_summary_rows(self):
        self.assertEqual(len(self.summary), 4)
        self.assertTrue(self.summary["all_feasible"].all())
        woa = self.summary[self.summary["algorithm"] == "Binary WOA"]
        self.assertTrue((woa["runs"] == 3).all())

    def test_summary_value_order(self):
        s = self.summary
        self.assertTrue((s["worst_value"] <= s["mean_value"] + 1e-9).all())
        self.assertTrue((s["mean_value"] <= s["best_value"] + 1e-9).all())

    def test_save_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = save_results(self.df, self.summary, tmp, tag="test")
            self.assertTrue(files["runs"].exists())
            self.assertTrue(files["summary"].exists())
            back = pd.read_csv(files["runs"], encoding="utf-8-sig")
            self.assertEqual(len(back), len(self.df))


class TestReferenceFallback(unittest.TestCase):
    def _write(self, tmp, data):
        path = Path(tmp) / "case.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def setUp(self):
        self.data = {
            "name": "case", "type": "uncorrelated", "n_items": 4, "capacity": 7,
            "items": [
                {"id": 1, "weight": 2, "value": 3},
                {"id": 2, "weight": 3, "value": 4},
                {"id": 3, "weight": 4, "value": 8},
                {"id": 4, "weight": 5, "value": 10},
            ],
        }

    def test_reference_from_backtracking(self):
        with tempfile.TemporaryDirectory() as tmp:
            df = run_benchmark([self._write(tmp, self.data)], runs=1, timeout=10, verbose=False)
        self.assertTrue((df["ref_source"] == "backtracking").all())
        self.assertTrue((df["ref_value"] == 13).all())

    def test_reference_from_dp_when_backtracking_times_out(self):
        algos = [AlgorithmSpec("Binary WOA", lambda s: BinaryWOASolver(10, 10, seed=s))]
        with tempfile.TemporaryDirectory() as tmp:
            df = run_benchmark([self._write(tmp, self.data)], algorithms=algos,
                               runs=2, timeout=10, verbose=False)
        self.assertTrue((df["ref_source"] == "dp_reference").all())
        self.assertTrue((df["ref_value"] == 13).all())

    def test_reference_best_known_without_dp(self):
        algos = [AlgorithmSpec("Binary WOA", lambda s: BinaryWOASolver(10, 10, seed=s))]
        with tempfile.TemporaryDirectory() as tmp:
            df = run_benchmark([self._write(tmp, self.data)], algorithms=algos, runs=2,
                               timeout=10, use_dp_reference=False, verbose=False)
        self.assertTrue((df["ref_source"] == "best_known").all())
        self.assertFalse(df["is_optimal"].any())


class TestListDatasets(unittest.TestCase):
    def test_filter_by_size(self):
        paths = list_datasets(sizes=[15])
        self.assertEqual(len(paths), 3)
        for p in paths:
            self.assertEqual(load_dataset(p)["n_items"], 15)

    def test_filter_by_type(self):
        paths = list_datasets(sizes=[15, 25], types=["strongly_correlated"])
        self.assertEqual(len(paths), 2)

    def test_sorted_by_size(self):
        sizes = [load_dataset(p)["n_items"] for p in list_datasets()]
        self.assertEqual(sizes, sorted(sizes))


class TestVisualizer(unittest.TestCase):
    def test_save_all_figures(self):
        from evaluation.visualizer import save_all_figures

        algos = default_algorithms(population_size=8, max_iterations=10)
        df, histories = run_benchmark([SMALL, MEDIUM], algorithms=algos, runs=2,
                                      timeout=10, keep_histories=True, verbose=False)
        with tempfile.TemporaryDirectory() as tmp:
            paths = save_all_figures(summarize(df), histories, tmp, timeout=10)
            self.assertGreaterEqual(len(paths), 3)
            for p in paths:
                self.assertTrue(p.exists())
                self.assertGreater(p.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
