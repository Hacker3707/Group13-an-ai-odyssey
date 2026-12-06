import itertools
import random
import unittest

from algorithms.backtracking import OriginalBacktrackingSolver
from algorithms.backtracking_bound_pruning import BoundPruningBacktrackingSolver
from knapsack.problem__0_1 import KnapsackInstance


class TestBoundPruningBacktracking(unittest.TestCase):
    def setUp(self):
        self.solver = BoundPruningBacktrackingSolver()

    def assert_consistent(self, instance, result):
        self.assertTrue(instance.is_feasible(result.solution))
        self.assertEqual(result.best_value, instance.value(result.solution))
        self.assertEqual(result.total_weight, instance.weight(result.solution))
        self.assertEqual(result.selected_items, instance.selected_ids(result.solution))
        self.assertLessEqual(result.metadata["nodes_to_best"], result.metadata["nodes_visited"])
        self.assertLessEqual(result.metadata["time_to_best"], result.exec_time)
        self.assertEqual(result.convergence_history, sorted(set(result.convergence_history)))

    def test_disabled_matches_original(self):
        instance = KnapsackInstance([5, 2, 3, 1], [9, 3, 8, 0], 5, ids=[8, 2, 6, 1])
        original = OriginalBacktrackingSolver().solve(instance, timeout=None)
        result = BoundPruningBacktrackingSolver(bound_pruning=False).solve(instance, timeout=None)
        self.assertEqual(result.algorithm_name, original.algorithm_name)
        self.assertEqual(result.solution, original.solution)
        self.assertEqual(result.best_value, original.best_value)
        self.assertEqual(result.total_weight, original.total_weight)
        self.assertEqual(result.convergence_history, original.convergence_history)
        self.assertEqual(result.metadata["nodes_visited"], original.metadata["nodes_visited"])
        self.assertFalse(result.metadata["bound_pruning"])
        self.assert_consistent(instance, result)

    def test_optimal_with_original_item_ids(self):
        instance = KnapsackInstance([10, 20, 30], [60, 100, 120], 50, ids=[101, 102, 103])
        result = self.solver.solve(instance, timeout=None)
        self.assert_consistent(instance, result)
        self.assertEqual((result.best_value, result.total_weight), (220, 50))
        self.assertEqual(result.selected_items, [102, 103])
        self.assertEqual(result.solution, [0, 1, 1])
        self.assertTrue(result.metadata["bound_pruning"])
        self.assertFalse(result.metadata["timed_out"])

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
                w = sum(a*b for a, b in zip(weights, bits))
                v = sum(a*b for a, b in zip(values, bits))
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

    def test_invalid_input(self):
        with self.assertRaises(TypeError):
            self.solver.solve({})
        with self.assertRaises(ValueError):
            self.solver.solve(KnapsackInstance([1], [1], 1), timeout=-1)

    def test_large_integer_ratios(self):
        big = 2 ** 53
        instance = KnapsackInstance([2, 2, 3], [big, big+1, big+2], 4)
        result = self.solver.solve(instance, timeout=None)
        self.assert_consistent(instance, result)
        self.assertEqual((result.best_value, result.total_weight), (2*big+1, 4))

    def test_pruning_reduces_nodes(self):
        instance = KnapsackInstance([1]*12, [1]*12, 6)
        disabled = BoundPruningBacktrackingSolver(bound_pruning=False).solve(instance, timeout=None)
        enabled = self.solver.solve(instance, timeout=None)
        self.assertEqual(enabled.best_value, disabled.best_value)
        self.assertEqual(enabled.total_weight, disabled.total_weight)
        self.assertGreater(enabled.metadata["nodes_pruned_bound"], 0)
        self.assertEqual(disabled.metadata["nodes_pruned_bound"], 0)
        self.assertLess(enabled.metadata["nodes_visited"], disabled.metadata["nodes_visited"])

    def test_pruning_does_not_reorder_dfs(self):
        instance = KnapsackInstance([5, 5, 5, 5], [1, 2, 3, 20], 5)
        enabled = self.solver.solve(instance, timeout=None)
        # The first feasible leaf picks item 0, not the highest-density item 3.
        self.assertEqual(enabled.convergence_history[0], 1)
        self.assertEqual(enabled.best_value, 20)
        self.assertEqual(enabled.solution, [0, 0, 0, 1])


if __name__ == "__main__":
    unittest.main()
