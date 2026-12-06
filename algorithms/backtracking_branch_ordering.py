import time
from fractions import Fraction
from typing import List, Optional

from algorithms.base_solver import BaseSolver, SolverResult
from knapsack.problem__0_1 import KnapsackInstance


class BranchOrderingBacktrackingSolver(BaseSolver):
    """DFS with optional descending value/weight item ordering.

    No bound-based pruning. Solution coordinates remain in original input order.
    Disable ordering to reproduce the original search tree with the same metrics.
    """

    def __init__(self, *, branch_ordering: bool = True):
        self.branch_ordering = branch_ordering

    def solve(
        self,
        instance: KnapsackInstance,
        timeout: Optional[float] = 60.0,
    ) -> SolverResult:
        if not isinstance(instance, KnapsackInstance):
            raise TypeError("instance must be an instance of KnapsackInstance.")
        if timeout is not None and timeout < 0:
            raise ValueError("timeout must be non-negative or None.")

        start_time = time.perf_counter()
        n = instance.n
        capacity = instance.C
        weights = instance.w.tolist()
        values = instance.v.tolist()

        # Sort indices, not the instance itself; Fraction avoids float ties.
        traversal_order = list(range(n))
        if self.branch_ordering:
            traversal_order.sort(
                key=lambda i: Fraction(values[i], weights[i]), reverse=True
            )

        best_value = 0
        best_weight = 0
        best_selection = [0] * n
        current_selection = [0] * n
        nodes_visited = 0
        nodes_to_best = 0
        time_to_best = 0.0
        timed_out = False
        convergence_history: List[int] = []

        def dfs(depth: int, cur_weight: int, cur_value: int) -> None:
            nonlocal best_value, best_weight, best_selection, nodes_visited
            nonlocal nodes_to_best, time_to_best, timed_out

            if timed_out:
                return
            if timeout is not None and time.perf_counter() - start_time >= timeout:
                timed_out = True
                return
            nodes_visited += 1

            # Preserve the original rule: maximize value, then minimize weight.
            if depth == n:
                if cur_value > best_value or (
                    cur_value == best_value and cur_weight < best_weight
                ):
                    if cur_value > best_value:
                        convergence_history.append(cur_value)
                        nodes_to_best = nodes_visited
                        time_to_best = time.perf_counter() - start_time
                    best_value = cur_value
                    best_weight = cur_weight
                    best_selection = current_selection.copy()
                return

            item = traversal_order[depth]
            # Include first, then exclude, as in Original Backtracking.
            next_weight = cur_weight + weights[item]
            if next_weight <= capacity:
                current_selection[item] = 1
                dfs(depth + 1, next_weight, cur_value + values[item])
                current_selection[item] = 0
            dfs(depth + 1, cur_weight, cur_value)

        dfs(0, 0, 0)
        exec_time = time.perf_counter() - start_time
        return SolverResult(
            algorithm_name="Backtracking + Branch Ordering" if self.branch_ordering else "Original Backtracking",
            best_value=instance.value(best_selection),
            total_weight=instance.weight(best_selection),
            selected_items=instance.selected_ids(best_selection),
            solution=best_selection,
            exec_time=exec_time,
            convergence_history=convergence_history,
            metadata={
                "nodes_visited": nodes_visited,
                "nodes_to_best": nodes_to_best,
                "time_to_best": time_to_best,
                "timed_out": timed_out,
                "timeout_limit": timeout,
                "branch_ordering": self.branch_ordering,
            },
        )
