import itertools
import random
import unittest

from algorithms.backtracking import OriginalBacktrackingSolver
from algorithms.backtracking_bound_pruning import BoundPruningBacktrackingSolver
from algorithms.backtracking_branch_and_bound import (
    BranchAndBoundBacktrackingSolver,
    build_backtracking_variants,
)
from algorithms.backtracking_branch_ordering import BranchOrderingBacktrackingSolver
from knapsack.problem__0_1 import KnapsackInstance


class TestBranchAndBoundBacktracking(unittest.TestCase):
    def setUp(self):
        self.solver = BranchAndBoundBacktrackingSolver()

    def assert_consistent(self, instance, result):
        self.assertTrue(instance.is_feasible(result.solution))
        self.assertEqual(result.best_value, instance.value(result.solution))
        self.assertEqual(result.total_weight, instance.weight(result.solution))
        self.assertEqual(result.selected_items, instance.selected_ids(result.solution))
        self.assertLessEqual(result.metadata["nodes_to_best"], result.metadata["nodes_visited"])
        self.assertLessEqual(result.metadata["time_to_best"], result.exec_time)
        self.assertEqual(result.convergence_history, sorted(set(result.convergence_history)))

    def test_four_configurations_match_individual_solvers(self):
        instance = KnapsackInstance(
            [5, 2, 3, 1, 4, 6],
            [9, 3, 8, 0, 7, 11],
            10,
            ids=[8, 2, 6, 1, 9, 4],
        )

        ori_ref = OriginalBacktrackingSolver().solve(instance, timeout=None)
        ord_ref = BranchOrderingBacktrackingSolver(branch_ordering=True).solve(instance, timeout=None)
        bnd_ref = BoundPruningBacktrackingSolver(bound_pruning=True).solve(instance, timeout=None)

        variants = build_backtracking_variants()
        ori = variants["Original Backtracking"].solve(instance, timeout=None)
        ord_only = variants["Backtracking + Branch Ordering"].solve(instance, timeout=None)
        bnd_only = variants["Backtracking + Bound-based Pruning"].solve(instance, timeout=None)
        bnb = variants["Branch and Bound"].solve(instance, timeout=None)

        for res in (ori, ord_only, bnd_only, bnb):
            self.assert_consistent(instance, res)
            self.assertEqual((res.best_value, res.total_weight), (ori_ref.best_value, ori_ref.total_weight))

        self.assertEqual(ori.metadata["nodes_visited"], ori_ref.metadata["nodes_visited"])
        self.assertEqual(ord_only.metadata["nodes_visited"], ord_ref.metadata["nodes_visited"])
        self.assertEqual(ord_only.convergence_history, ord_ref.convergence_history)
        self.assertEqual(bnd_only.metadata["nodes_visited"], bnd_ref.metadata["nodes_visited"])
        self.assertEqual(bnd_only.metadata["nodes_pruned_bound"], bnd_ref.metadata["nodes_pruned_bound"])

    def test_optimal_with_original_item_ids(self):
        instance = KnapsackInstance([10, 20, 30], [60, 100, 120], 50, ids=[101, 102, 103])
        result = self.solver.solve(instance, timeout=None)
        self.assert_consistent(instance, result)
        self.assertEqual((result.best_value, result.total_weight), (220, 50))
        self.assertEqual(result.selected_items, [102, 103])
        self.assertEqual(result.solution, [0, 1, 1])
        self.assertTrue(result.metadata["branch_ordering"])
        self.assertTrue(result.metadata["bound_pruning"])
        self.assertEqual(result.metadata["nodes_visited"], 12)
        self.assertEqual(result.metadata["nodes_pruned_bound"], 1)

    def test_random_against_exhaustive_search(self):
        rng = random.Random(13)
        for _ in range(60):
            n = rng.randint(1, 9)
            weights = [rng.randint(1, 12) for _ in range(n)]
            values = [rng.randint(0, 30) for _ in range(n)]
            capacity = rng.randint(0, sum(weights))
            instance = KnapsackInstance(weights, values, capacity)
            feasible = []
            for bits in itertools.product((0, 1), repeat=n):
                w = sum(a * b for a, b in zip(weights, bits))
                v = sum(a * b for a, b in zip(values, bits))
                if w <= capacity:
                    feasible.append((v, -w))
            expected_value, neg_weight = max(feasible)
            with self.subTest(weights=weights, values=values, capacity=capacity):
                result = self.solver.solve(instance, timeout=None)
                self.assert_consistent(instance, result)
                self.assertEqual((result.best_value, result.total_weight), (expected_value, -neg_weight))
                self.assertFalse(result.metadata["timed_out"])

    def test_equal_value_prefers_lower_weight(self):
        instance = KnapsackInstance([7, 5], [10, 10], 7, ids=[7, 11])
        result = self.solver.solve(instance, timeout=None)
        self.assert_consistent(instance, result)
        self.assertEqual((result.best_value, result.total_weight), (10, 5))
        self.assertEqual(result.selected_items, [11])

    def test_zero_capacity_and_zero_values(self):
        for instance in (KnapsackInstance([1, 2], [3, 4], 0), KnapsackInstance([1, 2], [0, 0], 3)):
            with self.subTest(capacity=instance.C):
                result = self.solver.solve(instance, timeout=None)
                self.assert_consistent(instance, result)
                self.assertEqual((result.best_value, result.total_weight), (0, 0))

    def test_zero_timeout(self):
        instance = KnapsackInstance([1, 2], [3, 4], 3)
        result = self.solver.solve(instance, timeout=0)
        self.assert_consistent(instance, result)
        self.assertTrue(result.metadata["timed_out"])
        self.assertEqual(result.metadata["nodes_visited"], 0)

    def test_positive_timeout_on_hard_instance(self):
        # Trường hợp khó cho B&B: mọi vật w=2, v=2, C=41 => Z*=40 nhưng cận trên tại nhánh đủ dung lượng luôn = 41
        instance = KnapsackInstance([2] * 40, [2] * 40, 41)
        result = self.solver.solve(instance, timeout=0.02)
        self.assert_consistent(instance, result)
        self.assertTrue(result.metadata["timed_out"])
        self.assertGreater(result.metadata["nodes_visited"], 0)

    def test_invalid_input(self):
        with self.assertRaises(TypeError):
            self.solver.solve({})
        with self.assertRaises(ValueError):
            self.solver.solve(KnapsackInstance([1], [1], 1), timeout=-1)

    def test_large_integer_ratios(self):
        big = 2 ** 53
        instance = KnapsackInstance([2, 2, 3], [big, big + 1, big + 2], 4)
        result = self.solver.solve(instance, timeout=None)
        self.assert_consistent(instance, result)
        self.assertEqual((result.best_value, result.total_weight), (2 * big + 1, 4))

    def test_bnb_outperforms_individual_mechanisms(self):
        # Vật có mật độ cao nhất đặt cuối mảng => Bound Pruning đơn lẻ gặp bất lợi vì best_value tăng chậm
        weights = [10, 10, 10, 10, 10, 10, 5, 5, 5, 5]
        values = [10, 11, 12, 13, 14, 15, 50, 55, 60, 65]
        instance = KnapsackInstance(weights, values, 20)

        variants = build_backtracking_variants()
        ori = variants["Original Backtracking"].solve(instance, timeout=None)
        ord_only = variants["Backtracking + Branch Ordering"].solve(instance, timeout=None)
        bnd_only = variants["Backtracking + Bound-based Pruning"].solve(instance, timeout=None)
        bnb = variants["Branch and Bound"].solve(instance, timeout=None)

        self.assertEqual(bnb.best_value, ori.best_value)
        self.assertLess(bnb.metadata["nodes_visited"], ori.metadata["nodes_visited"])
        self.assertLess(bnb.metadata["nodes_visited"], ord_only.metadata["nodes_visited"])
        self.assertLess(bnb.metadata["nodes_visited"], bnd_only.metadata["nodes_visited"])


if __name__ == "__main__":
    unittest.main()