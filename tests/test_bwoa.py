
import unittest

import numpy as np

from algorithms.base_solver import BaseSolver, SolverResult
from algorithms.bwoa import BinaryWOASolver
from knapsack.problem__0_1 import KnapsackInstance

import json
from pathlib import Path

DATASETS = Path(__file__).resolve().parents[1] / "data" / "datasets"


class TestBinaryWOASolver(unittest.TestCase):

    def setUp(self):
        self.instance = KnapsackInstance(
            w=[2, 3, 4, 5],
            v=[3, 4, 8, 10],
            C=7,
            ids=[101, 205, 310, 415],
        )

        self.solver = BinaryWOASolver(
            population_size=20,
            max_iterations=50,
            b=1.0,
            seed=42,
        )

    # --------------------------------------------------
    # 1. Solver interface
    # --------------------------------------------------

    def test_solver_inherits_base_solver(self):
        self.assertIsInstance(self.solver, BaseSolver)

    def test_solver_returns_solver_result(self):
        result = self.solver.solve(self.instance)

        self.assertIsInstance(result, SolverResult)

    def test_algorithm_name(self):
        result = self.solver.solve(self.instance)

        self.assertEqual(result.algorithm_name, "Binary WOA")

    # --------------------------------------------------
    # 2. Solution validity
    # --------------------------------------------------

    def test_solution_is_feasible(self):
        result = self.solver.solve(self.instance)

        selected_ids = result.selected_items

        x = np.array(
            [int(item_id in selected_ids) for item_id in self.instance.ids],
            dtype=np.int8,
        )

        self.assertTrue(self.instance.is_feasible(x))

    def test_total_weight_within_capacity(self):
        result = self.solver.solve(self.instance)

        self.assertLessEqual(
            result.total_weight,
            self.instance.C,
        )

    def test_result_value_matches_selected_items(self):
        result = self.solver.solve(self.instance)

        x = np.array(
            [int(item_id in result.selected_items)
             for item_id in self.instance.ids],
            dtype=np.int8,
        )

        self.assertEqual(
            result.best_value,
            self.instance.value(x),
        )

        self.assertEqual(
            result.total_weight,
            self.instance.weight(x),
        )

    def test_selected_items_are_original_ids(self):
        result = self.solver.solve(self.instance)

        for item_id in result.selected_items:
            self.assertIn(item_id, self.instance.ids)

    def test_selected_items_are_unique(self):
        result = self.solver.solve(self.instance)

        self.assertEqual(
            len(result.selected_items),
            len(set(result.selected_items)),
        )

    # --------------------------------------------------
    # 3. Repair mechanism
    # --------------------------------------------------

    def test_repair_overweight_solution(self):
        solution = np.array([1, 1, 1, 1], dtype=np.int8)

        repaired = self.solver._repair(
            solution,
            self.instance,
        )

        self.assertTrue(self.instance.is_feasible(repaired))

    def test_repair_preserves_feasible_solution(self):
        solution = np.array([1, 0, 1, 0], dtype=np.int8)

        repaired = self.solver._repair(
            solution,
            self.instance,
        )

        np.testing.assert_array_equal(repaired, solution)

    def test_repair_does_not_modify_original_solution(self):
        solution = np.array([1, 1, 1, 1], dtype=np.int8)
        original = solution.copy()

        self.solver._repair(solution, self.instance)

        np.testing.assert_array_equal(solution, original)

    # --------------------------------------------------
    # 4. Convergence history
    # --------------------------------------------------

    def test_convergence_history_not_empty(self):
        result = self.solver.solve(self.instance)

        self.assertGreater(len(result.convergence_history), 0)

    def test_convergence_history_is_non_decreasing(self):
        result = self.solver.solve(self.instance)

        history = result.convergence_history

        for i in range(1, len(history)):
            self.assertGreaterEqual(history[i], history[i - 1])

    def test_convergence_history_length(self):
        result = self.solver.solve(self.instance)

        self.assertEqual(
            len(result.convergence_history),
            self.solver.max_iterations + 1,
        )

    # --------------------------------------------------
    # 5. Reproducibility
    # --------------------------------------------------

    def test_same_seed_produces_same_result(self):
        solver1 = BinaryWOASolver(
            population_size=20,
            max_iterations=50,
            seed=42,
        )

        solver2 = BinaryWOASolver(
            population_size=20,
            max_iterations=50,
            seed=42,
        )

        result1 = solver1.solve(self.instance)
        result2 = solver2.solve(self.instance)

        self.assertEqual(result1.best_value, result2.best_value)
        self.assertEqual(result1.total_weight, result2.total_weight)
        self.assertEqual(result1.selected_items, result2.selected_items)

        self.assertEqual(
            result1.convergence_history,
            result2.convergence_history,
        )

    # --------------------------------------------------
    # 6. Parameter validation
    # --------------------------------------------------

    def test_invalid_population_size(self):
        with self.assertRaises(ValueError):
            BinaryWOASolver(population_size=1)

    def test_invalid_max_iterations(self):
        with self.assertRaises(ValueError):
            BinaryWOASolver(max_iterations=0)

    def test_invalid_spiral_parameter(self):
        with self.assertRaises(ValueError):
            BinaryWOASolver(b=0)

    # --------------------------------------------------
    # 7. Timeout
    # --------------------------------------------------

    def test_timeout_zero(self):
        solver = BinaryWOASolver(
            population_size=20,
            max_iterations=100,
            seed=42,
        )

        result = solver.solve(
            self.instance,
            timeout=0,
        )

        self.assertTrue(result.metadata["timed_out"])
        self.assertEqual(result.metadata["iterations_completed"], 0)

        # Initial population is still evaluated.
        self.assertGreaterEqual(result.metadata["evaluations"], 20)

    def test_timeout_metadata(self):
        result = self.solver.solve(
            self.instance,
            timeout=60,
        )

        self.assertIn("timed_out", result.metadata)
        self.assertIn("timeout_limit", result.metadata)
        self.assertIn("evaluations", result.metadata)
        self.assertIn("iterations_completed", result.metadata)

    # --------------------------------------------------
    # 8. Zero capacity
    # --------------------------------------------------

    def test_zero_capacity(self):
        instance = KnapsackInstance(
            w=[2, 3, 4],
            v=[3, 4, 8],
            C=0,
            ids=[10, 20, 30],
        )

        result = self.solver.solve(instance)

        self.assertEqual(result.best_value, 0)
        self.assertEqual(result.total_weight, 0)
        self.assertEqual(result.selected_items, [])

    # --------------------------------------------------
    # 9. Performance metadata
    # --------------------------------------------------

    def test_execution_time_non_negative(self):
        result = self.solver.solve(self.instance)

        self.assertGreaterEqual(result.exec_time, 0)

    def test_metadata_parameters(self):
        result = self.solver.solve(self.instance)

        self.assertEqual(
            result.metadata["population_size"],
            20,
        )

        self.assertEqual(
            result.metadata["max_iterations"],
            50,
        )

        self.assertEqual(
            result.metadata["seed"],
            42,
        )

    def test_evaluation_count(self):
        result = self.solver.solve(self.instance)

        expected = (
            self.solver.population_size
            * (self.solver.max_iterations + 1)
        )

        self.assertEqual(
            result.metadata["evaluations"],
            expected,
        )


class TestBWOADataset(unittest.TestCase):

    def setUp(self):
        self.solver = BinaryWOASolver(
            population_size=20,
            max_iterations=50,
            b=1.0,
            seed=42,
        )

    def test_all_datasets(self):
        """BWOA must run successfully on every JSON dataset."""

        paths = sorted(DATASETS.glob("*.json"))
        self.assertTrue(paths, "No JSON datasets found.")

        for path in paths:
            with self.subTest(dataset=path.name):
                data = json.loads(
                    path.read_text(encoding="utf-8")
                )

                instance = KnapsackInstance.from_dict(data)
                result = self.solver.solve(instance)

                self.assertIsInstance(result, SolverResult)
                self.assertGreaterEqual(result.best_value, 0)
                self.assertLessEqual(
                    result.total_weight,
                    instance.C,
                )

                self.assertTrue(
                    set(result.selected_items).issubset(
                        set(instance.ids)
                    )
                )

                self.assertEqual(
                    len(result.selected_items),
                    len(set(result.selected_items)),
                )

    def test_reference_solutions(self):
        """
        BWOA results must be feasible and cannot exceed
        the known optimal objective value.
        Exact optimality is not required for a heuristic.
        """

        filenames = (
            "small_n10_uncorrelated.json",
            "medium_n20_strongly_correlated.json",
        )

        for filename in filenames:
            with self.subTest(dataset=filename):
                path = DATASETS / filename

                self.assertTrue(
                    path.exists(),
                    f"Missing dataset: {filename}",
                )

                data = json.loads(
                    path.read_text(encoding="utf-8")
                )

                instance = KnapsackInstance.from_dict(data)
                result = self.solver.solve(instance)

                self.assertLessEqual(
                    result.best_value,
                    data["optimal_value"],
                )

                self.assertLessEqual(
                    result.total_weight,
                    instance.C,
                )

    def test_dataset_ids_are_preserved(self):
        """Selected IDs must refer to original dataset IDs."""

        paths = sorted(DATASETS.glob("*.json"))
        self.assertTrue(paths)

        for path in paths:
            with self.subTest(dataset=path.name):
                data = json.loads(
                    path.read_text(encoding="utf-8")
                )

                instance = KnapsackInstance.from_dict(data)
                result = self.solver.solve(instance)

                original_ids = {
                    item["id"] for item in data["items"]
                }

                self.assertTrue(
                    set(result.selected_items).issubset(original_ids)
                )

    def test_bwoa_reproducibility_on_dataset(self):
        """Same dataset and seed should produce same solution."""

        path = sorted(DATASETS.glob("*.json"))[0]
        data = json.loads(path.read_text(encoding="utf-8"))
        instance = KnapsackInstance.from_dict(data)

        solver1 = BinaryWOASolver(
            population_size=20,
            max_iterations=50,
            seed=42,
        )

        solver2 = BinaryWOASolver(
            population_size=20,
            max_iterations=50,
            seed=42,
        )

        result1 = solver1.solve(instance)
        result2 = solver2.solve(instance)

        self.assertEqual(result1.best_value, result2.best_value)
        self.assertEqual(result1.total_weight, result2.total_weight)
        self.assertEqual(result1.selected_items, result2.selected_items)



if __name__ == "__main__":
    unittest.main()
