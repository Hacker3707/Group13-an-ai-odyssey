import time
from typing import Any, Dict, List, Optional
from algorithms.base_solver import BaseSolver, SolverResult


class OriginalBacktrackingSolver(BaseSolver):
    """
    Thuật toán Quay lui nguyên bản (Original Backtracking) cho bài toán 0/1 Knapsack.
    Duyệt cây không gian trạng thái nhị phân theo chiều sâu (DFS)
    với điều kiện kiểm tra ràng buộc trọng lượng cơ bản.
    """

    def solve(
        self,
        items: List[Dict[str, Any]],
        capacity: int,
        timeout: Optional[float] = 60.0
    ) -> SolverResult:
        start_time = time.perf_counter()

        n = len(items)
        weights = [item["weight"] for item in items]
        values = [item["value"] for item in items]
        ids = [item["id"] for item in items]

        best_value = 0
        best_weight = 0
        best_selection = [0] * n
        current_selection = [0] * n

        nodes_visited = 0
        timed_out = False
        convergence_history: List[int] = []

        def dfs(idx: int, cur_weight: int, cur_value: int) -> None:
            nonlocal best_value, best_weight, best_selection
            nonlocal nodes_visited, timed_out

            if timed_out:
                return

            nodes_visited += 1

            # Kiểm tra quá thời gian sau mỗi 10.000 nút để không làm chậm thuật toán
            if timeout is not None and nodes_visited % 10000 == 0:
                if (time.perf_counter() - start_time) >= timeout:
                    timed_out = True
                    return

            # Điều kiện dừng: đã xét hết toàn bộ n vật phẩm
            if idx == n:
                if cur_value > best_value:
                    best_value = cur_value
                    best_weight = cur_weight
                    best_selection = current_selection.copy()
                    convergence_history.append(best_value)
                return

            # Nhánh 1: Thử chọn vật phẩm thứ idx (nếu không vượt sức chứa túi)
            if cur_weight + weights[idx] <= capacity:
                current_selection[idx] = 1
                dfs(idx + 1, cur_weight + weights[idx], cur_value + values[idx])
                current_selection[idx] = 0  # Quay lui (Backtrack)

            # Nhánh 2: Không chọn vật phẩm thứ idx
            dfs(idx + 1, cur_weight, cur_value)

        # Bắt đầu duyệt từ vật phẩm đầu tiên (chỉ số 0)
        dfs(0, 0, 0)

        exec_time = time.perf_counter() - start_time
        selected_items = [ids[i] for i in range(n) if best_selection[i] == 1]

        return SolverResult(
            algorithm_name="Original Backtracking",
            best_value=best_value,
            total_weight=best_weight,
            selected_items=selected_items,
            exec_time=exec_time,
            convergence_history=convergence_history,
            metadata={
                "nodes_visited": nodes_visited,
                "timed_out": timed_out,
                "timeout_limit": timeout,
            },
        )