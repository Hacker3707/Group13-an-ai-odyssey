import time
from fractions import Fraction
from typing import List, Optional

from algorithms.base_solver import BaseSolver, SolverResult
from knapsack.problem__0_1 import KnapsackInstance


class BoundPruningBacktrackingSolver(BaseSolver):
    """DFS in original input order with an optional fractional upper bound.

    Density sorting is used only to calculate the upper bound, never to order DFS.
    Disable pruning to reproduce the original search tree with the same metrics.
    """

    def __init__(self, *, bound_pruning: bool = True):
        self.bound_pruning = bound_pruning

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

        # This order is exclusively for the fractional relaxation, not DFS.
        density_order = (
            sorted(range(n), key=lambda i: Fraction(values[i], weights[i]), reverse=True)
            if self.bound_pruning else []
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
        nodes_pruned_bound = 0

        def upper_bound(depth: int, cur_weight: int, cur_value: int) -> int:
            """Floor of fractional relaxation on undecided items (integer objective)."""
            remaining = capacity - cur_weight
            bound = cur_value
            for item in density_order:
                if item < depth:
                    continue  # DFS has already decided this item.
                if remaining == 0:
                    break
                w, v = weights[item], values[item]
                if w <= remaining:
                    remaining -= w
                    bound += v
                else:
                    bound += (remaining * v) // w
                    break
            return bound

        def dfs(depth: int, cur_weight: int, cur_value: int) -> None:
            nonlocal best_value, best_weight, best_selection, nodes_visited
            nonlocal nodes_to_best, time_to_best, timed_out
            nonlocal nodes_pruned_bound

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

            if self.bound_pruning:
                bound = upper_bound(depth, cur_weight, cur_value)
                # Do not prune equal-value possibilities that could weigh less.
                if bound < best_value or (bound == best_value and cur_weight >= best_weight):
                    nodes_pruned_bound += 1
                    return

            item = depth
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
            algorithm_name="Backtracking + Bound-based Pruning" if self.bound_pruning else "Original Backtracking",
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
                "bound_pruning": self.bound_pruning,
                "nodes_pruned_bound": nodes_pruned_bound,
            },
        )
