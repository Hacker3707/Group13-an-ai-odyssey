import time
from typing import Dict, List, Optional

import numpy as np

from algorithms.base_solver import BaseSolver, SolverResult
from knapsack.problem__0_1 import KnapsackInstance

LOWER_BOUND = -6.0
UPPER_BOUND = 6.0

class IBWOACombinedSolver(BaseSolver):
    """
    Improved Binary Whale Optimization Algorithm for 0-1 Knapsack, combining multiple strategies:
    - V-shaped transfer function
    - Two-stage repair mechanism
    - Nonlinear position updating with mutation
    - Combined approach for exploration and exploitation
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
        while instance.weight(solution) > instance.capacity:
            value_to_weight = instance.values / instance.weights
            value_to_weight[solution == 0] = np.inf  # Ignore items not in the solution
            item_to_remove = np.argmin(value_to_weight)
            solution[item_to_remove] = 0  # Remove the item

        return solution



    
    