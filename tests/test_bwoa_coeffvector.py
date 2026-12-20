
import unittest
import numpy as np

from knapsack.problem__0_1 import KnapsackInstance
from algorithms.bwoa import BinaryWOASolver


class TestBinaryWOAVariants(unittest.TestCase):

    def setUp(self):
        """Create a small Knapsack instance for testing."""

        self.instance = KnapsackInstance(
            w=np.array([2, 3, 4, 5]),
            v=np.array([3, 4, 5, 8]),
            C=8,
        )

        self.solvers = [BinaryWOASolver]

        self.population_size = 10
        self.max_iterations = 20
        self.seed = 42

    def create_solver(self, solver_cls, **kwargs):
        """Create solver with common parameters."""

        params = {
            "population_size": self.population_size,
            "max_iterations": self.max_iterations,
            "seed": self.seed,
        }

        params.update(kwargs)

        return solver_cls(**params)

    def test_valid_initialization(self):
        """TC01: Both algorithms initialize successfully."""

        for solver_cls in self.solvers:
            with self.subTest(solver=solver_cls.__name__):
                solver = self.create_solver(solver_cls)

                self.assertEqual(
                    solver.population_size,
                    self.population_size
                )

                self.assertEqual(
                    solver.max_iterations,
                    self.max_iterations
                )

                self.assertEqual(solver.seed, self.seed)

    def test_invalid_population_size(self):
        """TC02: Population size must be at least 2."""

        for solver_cls in self.solvers:
            with self.subTest(solver=solver_cls.__name__):
                with self.assertRaises(ValueError):
                    solver_cls(population_size=1)

    def test_invalid_max_iterations(self):
        """TC03: Max iterations must be positive."""

        for solver_cls in self.solvers:
            with self.subTest(solver=solver_cls.__name__):
                with self.assertRaises(ValueError):
                    solver_cls(max_iterations=0)

    def test_invalid_b(self):
        """TC04: Spiral parameter b must be positive."""

        for solver_cls in self.solvers:
            with self.subTest(solver=solver_cls.__name__):
                with self.assertRaises(ValueError):
                    solver_cls(b=0)

    def test_solution_feasibility(self):
        """TC05: Returned solution must satisfy capacity."""

        for solver_cls in self.solvers:
            with self.subTest(solver=solver_cls.__name__):

                solver = self.create_solver(solver_cls)
                result = solver.solve(self.instance)

                self.assertLessEqual(
                    result.total_weight,
                    self.instance.C
                )

                self.assertGreaterEqual(
                    result.best_value,
                    0
                )

    def test_solution_value_and_weight(self):
        """TC06: Returned value and weight must be correct."""

        for solver_cls in self.solvers:
            with self.subTest(solver=solver_cls.__name__):

                solver = self.create_solver(solver_cls)
                result = solver.solve(self.instance)

                # Reconstruct binary solution from selected IDs.
                solution = np.array([
                    int(item_id in result.selected_items)
                    for item_id in self.instance.ids
                ], dtype=np.int8)

                self.assertEqual(
                    result.best_value,
                    self.instance.value(solution)
                )

                self.assertEqual(
                    result.total_weight,
                    self.instance.weight(solution)
                )

    def test_convergence_history(self):
        """TC07: Best-so-far value must never decrease."""

        for solver_cls in self.solvers:
            with self.subTest(solver=solver_cls.__name__):

                solver = self.create_solver(solver_cls)
                result = solver.solve(self.instance)

                history = result.convergence_history

                self.assertEqual(
                    len(history),
                    self.max_iterations + 1
                )

                for i in range(1, len(history)):
                    self.assertGreaterEqual(
                        history[i],
                        history[i - 1]
                    )

                self.assertEqual(
                    history[-1],
                    result.best_value
                )

    def test_evaluation_count(self):
        """TC08: Check the total number of evaluations."""

        for solver_cls in self.solvers:
            with self.subTest(solver=solver_cls.__name__):

                solver = self.create_solver(solver_cls)
                result = solver.solve(self.instance)

                expected = (
                    self.population_size
                    * (self.max_iterations + 1)
                )

                self.assertEqual(
                    result.metadata["evaluations"],
                    expected
                )

                self.assertEqual(
                    result.metadata["iterations_completed"],
                    self.max_iterations
                )

    def test_reproducibility(self):
        """TC09: Same seed should produce identical results."""

        for solver_cls in self.solvers:
            with self.subTest(solver=solver_cls.__name__):

                solver1 = self.create_solver(solver_cls)
                solver2 = self.create_solver(solver_cls)

                result1 = solver1.solve(self.instance)
                result2 = solver2.solve(self.instance)

                self.assertEqual(
                    result1.best_value,
                    result2.best_value
                )

                self.assertEqual(
                    result1.total_weight,
                    result2.total_weight
                )

                self.assertEqual(
                    result1.selected_items,
                    result2.selected_items
                )

                self.assertEqual(
                    result1.convergence_history,
                    result2.convergence_history
                )

    def test_timeout(self):
        """TC10: Solver must handle immediate timeout."""

        for solver_cls in self.solvers:
            with self.subTest(solver=solver_cls.__name__):

                solver = self.create_solver(solver_cls)

                result = solver.solve(
                    self.instance,
                    timeout=0.0
                )

                self.assertTrue(
                    result.metadata["timed_out"]
                )

                self.assertEqual(
                    result.metadata["iterations_completed"],
                    0
                )

                self.assertEqual(
                    result.metadata["evaluations"],
                    self.population_size
                )

                self.assertEqual(
                    len(result.convergence_history),
                    1
                )

    def test_best_whale_information(self):
        """Check whether best whale information is preserved."""

        for solver_cls in self.solvers:
            with self.subTest(solver=solver_cls.__name__):

                solver = self.create_solver(solver_cls)
                result = solver.solve(self.instance)

                metadata = result.metadata

                best_solution = np.array(
                    metadata["best_solution"],
                    dtype=np.int8
                )

                best_position = np.array(
                    metadata["best_position"]
                )

                # Check dimensions
                self.assertEqual(
                    len(best_solution),
                    self.instance.n
                )

                self.assertEqual(
                    len(best_position),
                    self.instance.n
                )

                # Check binary values
                self.assertTrue(
                    np.all(np.isin(best_solution, [0, 1]))
                )

                # Check feasibility
                self.assertLessEqual(
                    self.instance.weight(best_solution),
                    self.instance.C
                )

                # Check objective value
                self.assertEqual(
                    self.instance.value(best_solution),
                    result.best_value
                )


    if __name__ == "__main__":
        unittest.main()
