import time
from fractions import Fraction
from typing import List, Optional

from algorithms.base_solver import BaseSolver, SolverResult
from knapsack.problem__0_1 import KnapsackInstance


class BranchAndBoundBacktrackingSolver(BaseSolver):
    """Configurable Backtracking solver supporting Branch Ordering and Bound-based Pruning.

    Configurations:
        - (False, False): Original Backtracking
        - (True,  False): Backtracking + Branch Ordering
        - (False, True) : Backtracking + Bound-based Pruning
        - (True,  True) : Branch and Bound (Branch Ordering + Bound)
    """

    def __init__(
        self,
        *,
        branch_ordering: bool = True,
        bound_pruning: bool = True,
    ):
        self.branch_ordering = branch_ordering
        self.bound_pruning = bound_pruning

    @property
    def algorithm_name(self) -> str:
        if self.branch_ordering and self.bound_pruning:
            return "Branch and Bound"
        if self.branch_ordering:
            return "Backtracking + Branch Ordering"
        if self.bound_pruning:
            return "Backtracking + Bound-based Pruning"
        return "Original Backtracking"

    def solve(
        self,
        instance: KnapsackInstance,
        timeout: Optional[float] = 60.0,
        *,
        initial_solution: Optional[List[int]] = None,
    ) -> SolverResult:
        """Solve exactly, optionally starting from a feasible binary incumbent.

        The initial solution is a lower bound, not a restriction on the search.
        """
        if not isinstance(instance, KnapsackInstance):
            raise TypeError("instance must be an instance of KnapsackInstance.")
        if timeout is not None and timeout < 0:
            raise ValueError("timeout must be non-negative or None.")

        if initial_solution is not None and not instance.is_feasible(initial_solution):
            raise ValueError("initial_solution must be a feasible binary vector.")

        start_time = time.perf_counter()
        n = instance.n
        capacity = instance.C
        weights = instance.w.tolist()
        values = instance.v.tolist()

        # Thứ tự mật độ v_i / w_i giảm dần (dùng Fraction tránh sai số float)
        density_order = (
            sorted(range(n), key=lambda i: Fraction(values[i], weights[i]), reverse=True)
            if (self.branch_ordering or self.bound_pruning)
            else list(range(n))
        )

        # Thứ tự duyệt DFS: theo density_order nếu bật Branch Ordering, ngược lại theo thứ tự gốc
        traversal_order = density_order if self.branch_ordering else list(range(n))

        best_selection = ([int(bit) for bit in initial_solution]
                          if initial_solution is not None else [0] * n)
        best_value = instance.value(best_selection) if initial_solution is not None else 0
        best_weight = instance.weight(best_selection) if initial_solution is not None else 0
        initial_value = best_value
        current_selection = [0] * n

        nodes_visited = 0
        nodes_to_best = 0
        time_to_best = 0.0
        timed_out = False
        convergence_history: List[int] = [best_value] if best_value > 0 else []
        nodes_pruned_bound = 0

        def upper_bound(depth: int, cur_weight: int, cur_value: int) -> int:
            """Floor of fractional relaxation on undecided items (integer objective)."""
            remaining = capacity - cur_weight
            bound = cur_value

            if self.branch_ordering:
                # Khi đã sắp xếp DFS theo mật độ, các vật chưa xét nằm liên tiếp từ depth..n-1
                for pos in range(depth, n):
                    if remaining == 0:
                        break
                    item = traversal_order[pos]
                    w, v = weights[item], values[item]
                    if w <= remaining:
                        remaining -= w
                        bound += v
                    else:
                        bound += (remaining * v) // w
                        break
            else:
                # Khi DFS theo thứ tự gốc, bỏ qua các vật item < depth đã quyết định
                for item in density_order:
                    if item < depth:
                        continue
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

            # Điều kiện dừng: đã xét hết n đồ vật; tối đa giá trị, phá hòa theo trọng lượng nhỏ hơn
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

            # Cắt nhánh theo cận trên (không cắt nếu cùng giá trị nhưng có thể nhẹ hơn)
            if self.bound_pruning:
                bound = upper_bound(depth, cur_weight, cur_value)
                if bound < best_value or (bound == best_value and cur_weight >= best_weight):
                    nodes_pruned_bound += 1
                    return

            item = traversal_order[depth]
            # Nhánh 1: Chọn đồ vật item (nếu không vượt sức chứa)
            next_weight = cur_weight + weights[item]
            if next_weight <= capacity:
                current_selection[item] = 1
                dfs(depth + 1, next_weight, cur_value + values[item])
                current_selection[item] = 0

            # Nhánh 2: Không chọn đồ vật item
            dfs(depth + 1, cur_weight, cur_value)

        dfs(0, 0, 0)
        exec_time = time.perf_counter() - start_time

        return SolverResult(
            algorithm_name=self.algorithm_name,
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
                "bound_pruning": self.bound_pruning,
                "nodes_pruned_bound": nodes_pruned_bound,
                "initial_value": initial_value,
                "initial_solution_provided": initial_solution is not None,
            },
        )


def build_backtracking_variants() -> dict[str, BranchAndBoundBacktrackingSolver]:
    """Tạo trọn bộ 4 phiên bản thực nghiệm từ Original đến Branch and Bound."""
    return {
        "Original Backtracking": BranchAndBoundBacktrackingSolver(
            branch_ordering=False, bound_pruning=False
        ),
        "Backtracking + Branch Ordering": BranchAndBoundBacktrackingSolver(
            branch_ordering=True, bound_pruning=False
        ),
        "Backtracking + Bound-based Pruning": BranchAndBoundBacktrackingSolver(
            branch_ordering=False, bound_pruning=True
        ),
        "Branch and Bound": BranchAndBoundBacktrackingSolver(
            branch_ordering=True, bound_pruning=True
        ),
    }