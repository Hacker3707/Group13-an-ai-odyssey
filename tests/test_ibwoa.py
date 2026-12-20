import itertools
import json
import unittest
from pathlib import Path

import numpy as np

from algorithms.base_solver import BaseSolver, SolverResult
from algorithms.bwoa import BinaryWOASolver
from algorithms.ibwoa import ImprovedBinaryWOASolver, build_extra_variants, build_ibwoa_variants
from knapsack.problem__0_1 import KnapsackInstance

DATASETS = Path(__file__).resolve().parents[1] / "data" / "datasets"


def brute_force(instance: KnapsackInstance) -> int:
    best = 0
    for bits in itertools.product((0, 1), repeat=instance.n):
        x = np.array(bits, dtype=np.int8)
        if instance.is_feasible(x):
            best = max(best, instance.value(x))
    return best


def load(name: str) -> KnapsackInstance:
    with open(DATASETS / name, "r", encoding="utf-8") as f:
        return KnapsackInstance.from_dict(json.load(f))


def is_valid(result: SolverResult, instance: KnapsackInstance) -> bool:
    x = np.array([int(i in result.selected_items) for i in instance.ids], dtype=np.int8)
    return (
        instance.is_feasible(x)
        and instance.value(x) == result.best_value
        and instance.weight(x) == result.total_weight
    )


class TestIBWOAInterface(unittest.TestCase):
    def setUp(self):
        self.instance = KnapsackInstance(w=[2, 3, 4, 5], v=[3, 4, 8, 10], C=7, ids=[101, 205, 310, 415])

    def test_inherits_base_solver(self):
        self.assertIsInstance(ImprovedBinaryWOASolver(), BaseSolver)

    def test_returns_solver_result(self):
        result = ImprovedBinaryWOASolver(seed=1).solve(self.instance)
        self.assertIsInstance(result, SolverResult)

    def test_default_name_lists_mechanisms(self):
        solver = ImprovedBinaryWOASolver(v_shaped=True, nonlinear_mutation=True)
        self.assertIn("V-shaped", solver.name)
        # nonlinear_mutation=True là tham số cũ, bật cả hai cơ chế tách rời.
        self.assertIn("Nonlinear Convergence", solver.name)
        self.assertIn("Bit Mutation", solver.name)
        self.assertNotIn("Two-stage", solver.name)

    def test_custom_name(self):
        result = ImprovedBinaryWOASolver(name="IBWOA-X", seed=1).solve(self.instance)
        self.assertEqual(result.algorithm_name, "IBWOA-X")

    def test_metadata_records_mechanisms(self):
        result = ImprovedBinaryWOASolver(two_stage_repair=True, seed=1).solve(self.instance)
        meta = result.metadata
        self.assertTrue(meta["two_stage_repair"])
        self.assertFalse(meta["v_shaped"])
        self.assertFalse(meta["nonlinear_convergence"])
        self.assertFalse(meta["bit_mutation"])
        self.assertEqual(meta["mutation_rate"], 0.0)
        self.assertIn("last_improvement_iteration", meta)

    def test_default_mutation_rate_is_one_over_n(self):
        result = ImprovedBinaryWOASolver(nonlinear_mutation=True, seed=1).solve(self.instance)
        self.assertAlmostEqual(result.metadata["mutation_rate"], 1 / 4)

    def test_solution_vector_matches_selected_items(self):
        result = ImprovedBinaryWOASolver(seed=3).solve(self.instance)
        x = np.array(result.solution, dtype=np.int8)
        self.assertEqual(self.instance.selected_ids(x), result.selected_items)


class TestIBWOAValidation(unittest.TestCase):
    def test_invalid_population(self):
        with self.assertRaises(ValueError):
            ImprovedBinaryWOASolver(population_size=1)

    def test_invalid_iterations(self):
        with self.assertRaises(ValueError):
            ImprovedBinaryWOASolver(max_iterations=0)

    def test_invalid_b(self):
        with self.assertRaises(ValueError):
            ImprovedBinaryWOASolver(b=0)

    def test_invalid_mutation_rate(self):
        with self.assertRaises(ValueError):
            ImprovedBinaryWOASolver(mutation_rate=1.5)


class TestEquivalenceWithBWOA(unittest.TestCase):
    """Tắt cả ba cơ chế thì IBWOA phải cho kết quả giống hệt Binary WOA gốc."""

    def test_same_result_as_bwoa(self):
        for name in ("small_n10_uncorrelated.json", "medium_n20_strongly_correlated.json",
                     "knapsack_n50_weakly_correlated.json"):
            instance = load(name)
            for seed in range(3):
                with self.subTest(dataset=name, seed=seed):
                    a = BinaryWOASolver(15, 20, seed=seed).solve(instance)
                    b = ImprovedBinaryWOASolver(15, 20, seed=seed).solve(instance)
                    self.assertEqual(a.best_value, b.best_value)
                    self.assertEqual(a.selected_items, b.selected_items)
                    self.assertEqual(a.convergence_history, b.convergence_history)


class TestMechanisms(unittest.TestCase):
    def setUp(self):
        self.instance = KnapsackInstance(w=[2, 3, 4, 5, 9], v=[3, 4, 8, 10, 1], C=10)
        self.order_asc = np.argsort(self.instance.v / self.instance.w, kind="stable")
        self.order_desc = np.argsort(-(self.instance.v / self.instance.w), kind="stable")

    def test_drop_only_repair_removes_lowest_ratio(self):
        solver = ImprovedBinaryWOASolver()
        x = solver._repair(np.ones(5, dtype=np.int8), self.instance, self.order_asc, self.order_desc)
        self.assertTrue(self.instance.is_feasible(x))
        self.assertEqual(x[4], 0)  # vật có tỉ số thấp nhất bị bỏ đầu tiên

    def test_drop_only_repair_keeps_feasible_solution(self):
        solver = ImprovedBinaryWOASolver()
        x0 = np.array([1, 0, 0, 0, 0], dtype=np.int8)
        x = solver._repair(x0, self.instance, self.order_asc, self.order_desc)
        np.testing.assert_array_equal(x, x0)

    def test_two_stage_repair_fills_remaining_capacity(self):
        solver = ImprovedBinaryWOASolver(two_stage_repair=True)
        x = solver._repair(np.array([1, 0, 0, 0, 0], dtype=np.int8),
                           self.instance, self.order_asc, self.order_desc)
        self.assertTrue(self.instance.is_feasible(x))
        self.assertGreater(self.instance.value(x), 3)
        # Không còn vật nào chưa chọn mà vẫn nhét vừa.
        slack = self.instance.C - self.instance.weight(x)
        self.assertTrue(all(x[i] or self.instance.w[i] > slack for i in range(5)))

    def test_two_stage_repair_handles_overweight(self):
        solver = ImprovedBinaryWOASolver(two_stage_repair=True)
        x = solver._repair(np.ones(5, dtype=np.int8), self.instance, self.order_asc, self.order_desc)
        self.assertTrue(self.instance.is_feasible(x))

    def test_v_shaped_keeps_bits_when_not_moving(self):
        solver = ImprovedBinaryWOASolver(v_shaped=True)
        rng = np.random.default_rng(0)
        old = np.array([1, 0, 1, 0, 1], dtype=np.int8)
        pos = np.array([0.5, -2.0, 3.0, 0.0, -1.0])
        new = solver._to_binary(pos, pos.copy(), old, rng)
        np.testing.assert_array_equal(new, old)

    def test_v_shaped_flips_on_large_move(self):
        solver = ImprovedBinaryWOASolver(v_shaped=True)
        rng = np.random.default_rng(0)
        old = np.array([1, 0, 1, 0, 1], dtype=np.int8)
        new = solver._to_binary(np.full(5, 6.0), np.full(5, -6.0), old, rng)
        np.testing.assert_array_equal(new, 1 - old)

    def test_v_transfer_range(self):
        values = ImprovedBinaryWOASolver._v_transfer(np.linspace(-10, 10, 101))
        self.assertTrue(np.all((values >= 0) & (values <= 1)))
        self.assertEqual(ImprovedBinaryWOASolver._v_transfer(np.array([0.0]))[0], 0.0)

    def test_mutation_rate_zero_and_one(self):
        solver = ImprovedBinaryWOASolver()
        rng = np.random.default_rng(0)
        x = np.array([1, 0, 1, 0], dtype=np.int8)
        np.testing.assert_array_equal(solver._mutate(x, 0.0, rng), x)
        np.testing.assert_array_equal(solver._mutate(x, 1.0, rng), 1 - x)


class TestVariants(unittest.TestCase):
    def test_variants(self):
        variants = build_ibwoa_variants(seed=1)
        self.assertEqual(len(variants), 7)
        flags = {name: (s.v_shaped, s.two_stage_repair, s.nonlinear_convergence, s.bit_mutation)
                 for name, s in variants.items()}
        self.assertEqual(flags["IBWOA-1 V-shaped"], (True, False, False, False))
        self.assertEqual(flags["IBWOA-2 Two-stage Repair"], (False, True, False, False))
        self.assertEqual(flags["IBWOA-3A Nonlinear Convergence"], (False, False, True, False))
        self.assertEqual(flags["IBWOA-3B Bit Mutation"], (False, False, False, True))
        self.assertEqual(flags["IBWOA-3C Nonlinear + Mutation"], (False, False, True, True))
        self.assertEqual(flags["IBWOA-4 Combined"], (True, True, True, True))
        self.assertEqual(flags["IBWOA-5 Repair + Nonlinear + Mutation"], (False, True, True, True))

    def test_all_variants_feasible_on_datasets(self):
        for name in ("small_n10_uncorrelated.json", "knapsack_n50_strongly_correlated.json"):
            instance = load(name)
            for vname, solver in build_ibwoa_variants(20, 30, seed=7).items():
                with self.subTest(dataset=name, variant=vname):
                    result = solver.solve(instance)
                    self.assertTrue(is_valid(result, instance))

    def test_variants_reach_optimum_on_small_instances(self):
        rng = np.random.default_rng(11)
        for _ in range(5):
            n = int(rng.integers(5, 11))
            instance = KnapsackInstance(rng.integers(1, 20, n), rng.integers(1, 30, n),
                                        int(rng.integers(10, 40)))
            optimum = brute_force(instance)
            result = build_ibwoa_variants(20, 50, seed=0)["IBWOA-4 Combined"].solve(instance)
            self.assertEqual(result.best_value, optimum)

    def test_convergence_is_monotonic(self):
        instance = load("knapsack_n50_uncorrelated.json")
        for vname, solver in build_ibwoa_variants(10, 30, seed=2).items():
            with self.subTest(variant=vname):
                history = solver.solve(instance).convergence_history
                self.assertEqual(len(history), 31)
                self.assertTrue(all(a <= b for a, b in zip(history, history[1:])))

    def test_reproducible_with_seed(self):
        instance = load("knapsack_n35_weakly_correlated.json")
        a = build_ibwoa_variants(10, 20, seed=5)["IBWOA-4 Combined"].solve(instance)
        b = build_ibwoa_variants(10, 20, seed=5)["IBWOA-4 Combined"].solve(instance)
        self.assertEqual(a.selected_items, b.selected_items)

    def test_timeout_respected(self):
        instance = load("knapsack_n500_uncorrelated.json")
        solver = ImprovedBinaryWOASolver(30, 10_000, seed=0, v_shaped=True, two_stage_repair=True,
                                         nonlinear_mutation=True)
        result = solver.solve(instance, timeout=0.5)
        self.assertTrue(result.metadata["timed_out"])
        self.assertLess(result.exec_time, 2.0)
        self.assertTrue(is_valid(result, instance))


class TestExtraMechanisms(unittest.TestCase):
    def setUp(self):
        # Tham lam theo tỉ số chọn vật 2 và 1 (giá trị 10), tối ưu là vật 0 và 1 (giá trị 11).
        self.instance = KnapsackInstance(w=[6, 4, 5], v=[7, 4, 6], C=10)
        ratios = self.instance.v / self.instance.w
        self.order_desc = np.argsort(-ratios, kind="stable")

    def test_invalid_extra_parameters(self):
        with self.assertRaises(ValueError):
            ImprovedBinaryWOASolver(restart_after=0)
        with self.assertRaises(ValueError):
            ImprovedBinaryWOASolver(restart_fraction=0)
        with self.assertRaises(ValueError):
            ImprovedBinaryWOASolver(local_search_passes=0)

    def test_hill_climb_escapes_greedy_trap(self):
        solver = ImprovedBinaryWOASolver(local_search=True)
        start = np.array([0, 1, 1], dtype=np.int8)
        improved, moves, checks = solver._hill_climb(start, self.instance, self.order_desc)
        self.assertTrue(self.instance.is_feasible(improved))
        self.assertGreaterEqual(moves, 1)
        self.assertGreaterEqual(checks, moves)
        self.assertEqual(self.instance.value(improved), 11)

    def test_hill_climb_never_worse(self):
        solver = ImprovedBinaryWOASolver(local_search=True)
        rng = np.random.default_rng(3)
        for _ in range(30):
            n = int(rng.integers(3, 12))
            inst = KnapsackInstance(rng.integers(1, 20, n), rng.integers(1, 30, n), int(rng.integers(5, 50)))
            order_desc = np.argsort(-(inst.v / inst.w), kind="stable")
            order_asc = np.argsort(inst.v / inst.w, kind="stable")
            x = solver._repair((rng.random(n) < 0.5).astype(np.int8), inst, order_asc, order_desc)
            y, _, _ = solver._hill_climb(x, inst, order_desc)
            self.assertTrue(inst.is_feasible(y))
            self.assertGreaterEqual(inst.value(y), inst.value(x))

    def test_align_position_decodes_to_solution(self):
        pos = np.array([-3.0, 0.1, 5.0, -0.2])
        sol = np.array([1, 0, 1, 1], dtype=np.int8)
        aligned = ImprovedBinaryWOASolver._align_position(pos, sol)
        np.testing.assert_array_equal((aligned > 0).astype(np.int8), sol)
        self.assertTrue(np.all(np.abs(aligned) >= 2.0))

    def test_restart_triggers_on_stagnation(self):
        instance = KnapsackInstance(w=[2, 3, 4], v=[3, 4, 5], C=5)
        result = ImprovedBinaryWOASolver(10, 50, seed=0, restart_after=5).solve(instance)
        self.assertGreater(result.metadata["restarts"], 0)

    def test_restart_off_by_default(self):
        instance = KnapsackInstance(w=[2, 3, 4], v=[3, 4, 5], C=5)
        result = ImprovedBinaryWOASolver(10, 50, seed=0).solve(instance)
        self.assertEqual(result.metadata["restarts"], 0)
        self.assertEqual(result.metadata["local_search_moves"], 0)

    def test_extra_variants_flags(self):
        variants = build_extra_variants(seed=1)
        self.assertEqual(len(variants), 5)
        for solver in variants.values():
            self.assertTrue(solver.two_stage_repair and solver.nonlinear_convergence and solver.bit_mutation)
            self.assertFalse(solver.v_shaped)
        self.assertEqual(variants["IBWOA-6 Restart"].restart_after, 15)
        self.assertTrue(variants["IBWOA-7 Local Search"].local_search)
        self.assertTrue(variants["IBWOA-8 Vector Coefficients"].vector_coefficients)
        self.assertTrue(variants["IBWOA-10 Best Elitism"].best_elitism)
        both = variants["IBWOA-9 Restart + Local Search"]
        self.assertTrue(both.local_search and both.restart_after == 15)

    def test_extra_variants_feasible_and_monotonic(self):
        for name in ("small_n10_uncorrelated.json", "knapsack_n100_strongly_correlated.json"):
            instance = load(name)
            for vname, solver in build_extra_variants(15, 40, seed=4).items():
                with self.subTest(dataset=name, variant=vname):
                    result = solver.solve(instance)
                    self.assertTrue(is_valid(result, instance))
                    h = result.convergence_history
                    self.assertEqual(len(h), 41)
                    self.assertTrue(all(a <= b for a, b in zip(h, h[1:])))

    def test_extra_variants_reach_optimum_on_small_instances(self):
        rng = np.random.default_rng(21)
        for _ in range(5):
            n = int(rng.integers(5, 11))
            instance = KnapsackInstance(rng.integers(1, 20, n), rng.integers(1, 30, n),
                                        int(rng.integers(10, 40)))
            optimum = brute_force(instance)
            for vname, solver in build_extra_variants(15, 40, seed=0).items():
                with self.subTest(variant=vname):
                    self.assertEqual(solver.solve(instance).best_value, optimum)


if __name__ == "__main__":
    unittest.main()
