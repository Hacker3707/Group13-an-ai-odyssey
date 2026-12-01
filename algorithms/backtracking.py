import time
from typing import List, Optional
from algorithms.base_solver import BaseSolver, SolverResult
from knapsack.problem__0_1 import KnapsackInstance


class OriginalBacktrackingSolver(BaseSolver):
    """
    Thuật toán Quay lui nguyên bản (Original Backtracking) cho bài toán 0-1 Knapsack.
    Duyệt cây không gian trạng thái nhị phân theo chiều sâu (DFS)
    với điều kiện kiểm tra ràng buộc trọng lượng cơ bản.
    """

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
        # Chuyển sang list thuần để truy xuất trong đệ quy DFS nhanh hơn numpy scalar
        weights = instance.w.tolist()
        values = instance.v.tolist()

        best_value = 0
        best_weight = 0
        best_selection = [0] * n
        current_selection = [0] * n

        nodes_visited = 0
        timed_out = False
        convergence_history: List[int] = []

        def dfs(idx: int, cur_weight: int, cur_value: int) -> None:
            nonlocal best_value, best_weight, best_selection, nodes_visited, timed_out

            if timed_out:
                return

            nodes_visited += 1

            # Kiểm tra quá thời gian định kỳ mỗi 5.000 nút
            if timeout is not None and nodes_visited % 5000 == 0:
                if (time.perf_counter() - start_time) >= timeout:
                    timed_out = True
                    return

            # Điều kiện dừng: đã xét hết n vật phẩm
            if idx == n:
                if cur_value > best_value or (
                    cur_value == best_value and cur_weight < best_weight
                ):
                    if cur_value > best_value:
                        convergence_history.append(cur_value)
                    best_value = cur_value
                    best_weight = cur_weight
                    best_selection = current_selection.copy()
                return

            # Nhánh 1: Thử chọn vật phẩm thứ idx (nếu không vượt sức chứa C)
            next_weight = cur_weight + weights[idx]
            if next_weight <= capacity:
                current_selection[idx] = 1
                dfs(idx + 1, next_weight, cur_value + values[idx])
                current_selection[idx] = 0  # Quay lui (Backtrack)

            # Nhánh 2: Không chọn vật phẩm thứ idx
            dfs(idx + 1, cur_weight, cur_value)

        if timeout == 0:
            timed_out = True
        else:
            dfs(0, 0, 0)

        exec_time = time.perf_counter() - start_time

        # Dùng trực tiếp các phương thức của KnapsackInstance để đảm bảo đồng bộ
        final_value = instance.value(best_selection)
        final_weight = instance.weight(best_selection)
        selected_items = instance.selected_ids(best_selection)

        return SolverResult(
            algorithm_name="Original Backtracking",
            best_value=final_value,
            total_weight=final_weight,
            selected_items=selected_items,
            solution=best_selection,
            exec_time=exec_time,
            convergence_history=convergence_history,
            metadata={
                "nodes_visited": nodes_visited,
                "timed_out": timed_out,
                "timeout_limit": timeout,
            },
        )