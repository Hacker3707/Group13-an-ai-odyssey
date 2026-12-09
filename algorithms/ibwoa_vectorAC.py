import time
from typing import List, Optional

import numpy as np

from knapsack.problem__0_1 import KnapsackInstance
from algorithms.base_solver import BaseSolver, SolverResult


class BinaryCoeffVectorWOASolver(BaseSolver):

    """
    Binary Whale Optimization Algorithm for 0-1 Knapsack, replace Scalar Coefficients with Vector Coefficients.
    """
    def __init__(
        self,
        population_size: int = 30,
        max_iterations: int = 100,
        b: float = 1.0,
        seed: Optional[int] = None,
    ):
        if population_size < 2:
            raise ValueError("population_size must be at least 2.")

        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1.")

        if b <= 0:
            raise ValueError("b must be positive.")

        self.population_size = population_size
        self.max_iterations = max_iterations
        self.b = b
        self.seed = seed

    def _sigmoid(self, x: np.ndarray) -> np.ndarray:
        """Convert continuous positions into probabilities."""
        x = np.clip(x, -60, 60)
        return 1.0 / (1.0 + np.exp(-x))

    def _decode(
        self,
        position: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Convert continuous position into a binary solution."""
        probabilities = self._sigmoid(position)

        return (
            rng.random(len(position)) < probabilities
        ).astype(np.int8)

    def _repair(
        self,
        solution: np.ndarray,
        instance: KnapsackInstance,
    ) -> np.ndarray:
        """
        Repair overweight solutions by removing items
        with the lowest value-to-weight ratio.
        """
        solution = solution.copy()

        if instance.weight(solution) <= instance.C:
            return solution

        selected_indices = np.flatnonzero(solution == 1)

        ratios = (
            instance.v[selected_indices]
            / instance.w[selected_indices]
        )

        # Remove least valuable items per unit of weight first.
        removal_order = selected_indices[
            np.argsort(ratios, kind="stable")
        ]

        for idx in removal_order:
            if instance.weight(solution) <= instance.C:
                break

            solution[idx] = 0

        return solution

    def solve(
        self,
        instance: KnapsackInstance,
        timeout: Optional[float] = 60.0,
    ) -> SolverResult:

        start_time = time.perf_counter()
        rng = np.random.default_rng(self.seed)

        n = instance.n
        population_size = self.population_size

        # Continuous search space for binary transfer.
        lower_bound = -6.0
        upper_bound = 6.0

        # Initialize whale population.
        positions = rng.uniform(
            lower_bound,
            upper_bound,
            size=(population_size, n),
        )

        best_value = 0
        best_weight = 0
        best_selection = np.zeros(n, dtype=np.int8)
        best_position = positions[0].copy()

        convergence_history: List[int] = []

        evaluations = 0
        iterations_completed = 0
        timed_out = False

        # Evaluate initial population.
        for i in range(population_size):
            solution = self._decode(positions[i], rng)
            solution = self._repair(solution, instance)

            current_value = instance.value(solution)
            evaluations += 1

            if current_value > best_value:
                best_value = current_value
                best_weight = instance.weight(solution)
                best_selection = solution.copy()
                best_position = positions[i].copy()

        convergence_history.append(best_value)

        
        # Main WOA loop.
        for t in range(self.max_iterations):

            if timeout is not None:
                if time.perf_counter() - start_time >= timeout:
                    timed_out = True
                    break

            # Linearly decrease a from 2 to 0.
            a = 2.0 - 2.0 * t / self.max_iterations

            for i in range(population_size):

                if timeout is not None:
                    if time.perf_counter() - start_time >= timeout:
                        timed_out = True
                        break

                # Generate Vector A and C.
                r1 = rng.random(n)
                r2 = rng.random(n)

                A = 2.0 * a * r1 - a
                C = 2.0 * r2

                p = rng.random()
                l = rng.uniform(-1.0, 1.0)

                current = positions[i].copy()

                # Encircling prey or searching for another whale.
                if p < 0.5:

                    # Exploitation: Encircling prey.
                    D_best = np.abs(
                        C * best_position - current
                    )

                    encircling_position = (
                        best_position - A * D_best
                    )

                    # Exploration: Search for another whale.
                    candidate_indices = np.concatenate((
                        np.arange(i),
                        np.arange(i + 1, population_size)
                    ))

                    rand_index = rng.choice(candidate_indices)
                    rand_pos = positions[rand_index]

                    D_rand = np.abs(
                        C * rand_pos - current
                    )

                    exploration_position = (
                        rand_pos - A * D_rand
                    )

                    # Select mechanism independently for each dimension.
                    mask = np.abs(A) < 1

                    new_position = np.where(
                        mask,
                        encircling_position,
                        exploration_position
                    )

                else:
                    # Spiral updating mechanism.
                    D = np.abs(best_position - current)

                    new_position = (
                        D
                        * np.exp(self.b * l)
                        * np.cos(2.0 * np.pi * l)
                        + best_position
                    )

                # Keep positions within search bounds.
                new_position = np.clip(
                    new_position,
                    lower_bound,
                    upper_bound,
                )

                positions[i] = new_position

                # Binary conversion and feasibility repair.
                solution = self._decode(new_position, rng)
                solution = self._repair(solution, instance)

                current_value = instance.value(solution)
                current_weight = instance.weight(solution)

                evaluations += 1

                # Update global best.
                if current_value > best_value:
                    best_value = current_value
                    best_weight = current_weight
                    best_selection = solution.copy()
                    best_position = new_position.copy()

            if timed_out:
                break

            iterations_completed += 1

            # Record the best-so-far value.
            convergence_history.append(best_value)


        exec_time = time.perf_counter() - start_time

        selected_items = instance.selected_ids(best_selection)

        return SolverResult(
            algorithm_name="Binary Coefficient Vector WOA",
            best_value=int(best_value),
            total_weight=int(best_weight),
            selected_items=selected_items,
            exec_time=exec_time,
            convergence_history=convergence_history,
            metadata={
                "population_size": self.population_size,
                "max_iterations": self.max_iterations,
                "iterations_completed": iterations_completed,
                "b": self.b,
                "seed": self.seed,
                "evaluations": evaluations,
                "timed_out": timed_out,
                "timeout_limit": timeout,
                "best_solution": best_selection.astype(int).tolist(),
                "best_position": best_position.tolist(),
            },
        )
