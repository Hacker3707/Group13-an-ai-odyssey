import itertools
import math
import random
import unittest
from unittest.mock import patch

from algorithms.base_solver import SolverResult
from algorithms.backtracking_branch_and_bound import BranchAndBoundBacktrackingSolver
from algorithms.ibwoa_btrack__combined import IBWOACombinedSolver
from knapsack.problem__0_1 import KnapsackInstance


class TestSeededBranchAndBound(unittest.TestCase):
    def test_seed_retained_at_zero_timeout(self):
        instance = KnapsackInstance([10, 20, 30], [60, 100, 120], 50)
        seed = [0, 1, 1]
        result = BranchAndBoundBacktrackingSolver().solve(instance, timeout=0, initial_solution=seed)
        self.assertEqual(result.solution, seed)
        self.assertEqual(result.best_value, 220)
        self.assertEqual(result.metadata['initial_value'], 220)
        self.assertEqual(result.metadata['nodes_visited'], 0)
        self.assertTrue(result.metadata['timed_out'])

    def test_invalid_seed(self):
        instance = KnapsackInstance([2, 3], [4, 6], 3)
        for seed in ([1, 1], [2, 0], [1], [0.5, 0]):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                BranchAndBoundBacktrackingSolver().solve(instance, initial_solution=seed)

    def test_equal_value_lighter_solution_remains_searchable(self):
        instance = KnapsackInstance([7, 5], [10, 10], 7, ids=[101, 102])
        seed = [1, 0]
        result = BranchAndBoundBacktrackingSolver().solve(instance, timeout=None, initial_solution=seed)
        self.assertEqual(result.solution, [0, 1])
        self.assertEqual(result.total_weight, 5)
        self.assertEqual(result.best_value, 10)
        self.assertEqual(seed, [1, 0])

    def test_seed_reduces_nodes_on_reference_example(self):
        instance = KnapsackInstance([10, 20, 30], [60, 100, 120], 50)
        solver = BranchAndBoundBacktrackingSolver()
        baseline = solver.solve(instance, timeout=None)
        seeded = solver.solve(instance, timeout=None, initial_solution=[0, 1, 1])
        self.assertEqual(seeded.best_value, baseline.best_value)
        self.assertLess(seeded.metadata['nodes_visited'], baseline.metadata['nodes_visited'])


class TestIBWOACombinedSolver(unittest.TestCase):
    def setUp(self):
        self.instance = KnapsackInstance([10, 20, 30], [60, 100, 120], 50, ids=[101, 102, 103])
        self.options = dict(population_size=6, max_iterations=5, seed=42)

    def assert_consistent(self, instance, result):
        self.assertTrue(instance.is_feasible(result.solution))
        self.assertEqual(result.best_value, instance.value(result.solution))
        self.assertEqual(result.total_weight, instance.weight(result.solution))
        self.assertEqual(result.selected_items, instance.selected_ids(result.solution))
        self.assertEqual(result.convergence_history, sorted(set(result.convergence_history)))
        self.assertEqual(result.convergence_history[-1], result.best_value)

    def test_hybrid_passes_incumbent_and_proves_optimum(self):
        result = IBWOACombinedSolver(**self.options).solve(self.instance, timeout=None)
        self.assert_consistent(self.instance, result)
        self.assertEqual(result.best_value, 220)
        self.assertEqual(result.metadata['woa_best_value'], result.metadata['backtracking_initial_value'])
        self.assertTrue(result.metadata['optimality_proven'])
        self.assertFalse(result.metadata['timed_out'])
        self.assertGreater(result.metadata['evaluations'], 0)
        self.assertGreater(result.metadata['nodes_visited'], 0)

    def test_woa_only_matches_same_preset(self):
        hybrid = IBWOACombinedSolver(**self.options, use_backtracking=False, woa_variant='IBWOA-5')
        direct = hybrid._build_woa().solve(self.instance, timeout=None)
        result = hybrid.solve(self.instance, timeout=None)
        self.assert_consistent(self.instance, result)
        self.assertEqual(result.solution, direct.solution)
        self.assertFalse(result.metadata['backtracking_started'])
        self.assertEqual(result.metadata['nodes_visited'], 0)
        self.assertFalse(result.metadata['optimality_proven'])

    def test_backtracking_only_matches_standalone(self):
        result = IBWOACombinedSolver(**self.options, use_woa=False).solve(self.instance, timeout=None)
        direct = BranchAndBoundBacktrackingSolver().solve(self.instance, timeout=None)
        self.assert_consistent(self.instance, result)
        self.assertEqual(result.solution, direct.solution)
        self.assertEqual(result.metadata['nodes_visited'], direct.metadata['nodes_visited'])
        self.assertEqual(result.metadata['evaluations'], 0)
        self.assertFalse(result.metadata['woa_started'])

    def test_suboptimal_woa_solution_is_improved(self):
        initial = SolverResult('mock IBWOA', 160, 30, [101, 102], 0,
                               convergence_history=[100, 160], solution=[1, 1, 0])
        with patch.object(IBWOACombinedSolver, '_build_woa') as build:
            build.return_value.solve.return_value = initial
            result = IBWOACombinedSolver(**self.options).solve(self.instance, timeout=None)
        self.assert_consistent(self.instance, result)
        self.assertEqual(result.best_value, 220)
        self.assertEqual(result.metadata['backtracking_initial_value'], 160)
        self.assertEqual(result.metadata['backtracking_improvement'], 60)

    def test_infeasible_woa_result_rejected(self):
        initial = SolverResult('mock IBWOA', 280, 60, [101, 102, 103], 0, solution=[1, 1, 1])
        with patch.object(IBWOACombinedSolver, '_build_woa') as build:
            build.return_value.solve.return_value = initial
            with self.assertRaises(RuntimeError):
                IBWOACombinedSolver(**self.options).solve(self.instance, timeout=None)

    def test_zero_timeout(self):
        for flags in ({}, {'use_backtracking': False}, {'use_woa': False}):
            with self.subTest(flags=flags):
                result = IBWOACombinedSolver(**self.options, **flags).solve(self.instance, timeout=0)
                self.assert_consistent(self.instance, result)
                self.assertEqual(result.best_value, 0)
                self.assertTrue(result.metadata['timed_out'])
                self.assertFalse(result.metadata['optimality_proven'])
                self.assertFalse(result.metadata['woa_started'])
                self.assertFalse(result.metadata['backtracking_started'])

    def test_woa_quota_timeout_is_not_global_timeout_if_bnb_finishes(self):
        initial = SolverResult('mock IBWOA', 160, 30, [101, 102], 0,
                               metadata={'timed_out': True}, solution=[1, 1, 0])
        with patch.object(IBWOACombinedSolver, '_build_woa') as build:
            build.return_value.solve.return_value = initial
            result = IBWOACombinedSolver(**self.options).solve(self.instance, timeout=10)
            self.assertGreater(build.return_value.solve.call_args.kwargs['timeout'], 0)
            self.assertLessEqual(build.return_value.solve.call_args.kwargs['timeout'], 2.5)
        self.assertTrue(result.metadata['woa_timed_out'])
        self.assertFalse(result.metadata['timed_out'])
        self.assertTrue(result.metadata['optimality_proven'])
        self.assertLessEqual(result.metadata['backtracking_time_budget'], 10)
        self.assertEqual(result.best_value, 220)

    def test_global_budget_expired_after_woa_retains_incumbent(self):
        initial = SolverResult('mock IBWOA', 160, 30, [101, 102], 1,
                               metadata={'timed_out': True}, solution=[1, 1, 0])
        clock = [0.0]
        def finish_after_deadline(*args, **kwargs):
            clock[0] = 1.1
            return initial
        with patch('algorithms.ibwoa_btrack__combined.time.perf_counter', side_effect=lambda: clock[0]), \
             patch.object(IBWOACombinedSolver, '_build_woa') as build:
            build.return_value.solve.side_effect = finish_after_deadline
            result = IBWOACombinedSolver(**self.options).solve(self.instance, timeout=1)
        self.assert_consistent(self.instance, result)
        self.assertEqual(result.best_value, 160)
        self.assertTrue(result.metadata['timed_out'])
        self.assertFalse(result.metadata['backtracking_started'])
        self.assertFalse(result.metadata['optimality_proven'])

    def test_backtracking_timeout_keeps_woa_solution(self):
        # Fractional bound remains 41 but the integer optimum is 40.
        instance = KnapsackInstance([2] * 40, [2] * 40, 41)
        result = IBWOACombinedSolver(**self.options).solve(instance, timeout=0.05)
        self.assert_consistent(instance, result)
        self.assertIsNotNone(result.metadata['woa_best_value'])
        self.assertGreaterEqual(result.best_value, result.metadata['woa_best_value'])
        self.assertTrue(result.metadata['timed_out'])
        self.assertFalse(result.metadata['optimality_proven'])

    def test_random_instances_match_exhaustive_search(self):
        rng = random.Random(19)
        for n in range(1, 10):
            for _ in range(3):
                weights = [rng.randint(1, 10) for _ in range(n)]
                values = [rng.randint(0, 20) for _ in range(n)]
                capacity = rng.randint(0, sum(weights))
                instance = KnapsackInstance(weights, values, capacity)
                expected = max((sum(v*b for v,b in zip(values,bits)), -sum(w*b for w,b in zip(weights,bits)))
                               for bits in itertools.product((0,1), repeat=n)
                               if sum(w*b for w,b in zip(weights,bits)) <= capacity)
                with self.subTest(n=n, capacity=capacity):
                    result = IBWOACombinedSolver(**self.options).solve(instance, timeout=None)
                    self.assert_consistent(instance, result)
                    self.assertEqual((result.best_value, -result.total_weight), expected)
                    self.assertTrue(result.metadata['optimality_proven'])

    def test_zero_capacity_and_zero_values(self):
        for instance in (KnapsackInstance([1, 2], [3, 4], 0), KnapsackInstance([1, 2], [0, 0], 3)):
            result = IBWOACombinedSolver(**self.options).solve(instance, timeout=None)
            self.assert_consistent(instance, result)
            self.assertEqual((result.best_value, result.total_weight), (0, 0))

    def test_invalid_configuration(self):
        for kwargs in ({'population_size': 1}, {'max_iterations': 0}, {'b': math.nan},
                       {'woa_time_fraction': 0}, {'woa_time_fraction': 1},
                       {'use_woa': False, 'use_backtracking': False}, {'woa_variant': 'unknown'}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                IBWOACombinedSolver(**kwargs)
        solver = IBWOACombinedSolver(**self.options)
        with self.assertRaises(TypeError):
            solver.solve({})
        for timeout in (-1, math.nan, math.inf):
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                solver.solve(self.instance, timeout=timeout)


if __name__ == '__main__':
    unittest.main()
