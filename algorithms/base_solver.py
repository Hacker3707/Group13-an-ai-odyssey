from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Any


@dataclass
class SolverResult:
    """Chuẩn đối tượng kết quả trả về cho mọi thuật toán giải Knapsack."""
    algorithm_name: str
    best_value: int
    total_weight: int
    selected_items: List[int]           # Danh sách ID các vật phẩm được chọn
    exec_time: float                    # Thời gian thực thi (giây)
    convergence_history: List[int] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseSolver(ABC):
    """Lớp trừu tượng định nghĩa chuẩn đầu vào/ra cho các thuật toán."""

    @abstractmethod
    def solve(self, items: List[Dict[str, Any]], capacity: int, **kwargs) -> SolverResult:
        """
        Giải bài toán 0/1 Knapsack.

        Args:
            items: Danh sách vật phẩm, mỗi phần tử có dạng {'id': int, 'weight': int, 'value': int}
            capacity: Sức chứa tối đa W của cái túi

        Returns:
            SolverResult: Kết quả tối ưu tìm được
        """
        pass