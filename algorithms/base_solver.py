from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List
from knapsack.problem__0_1 import KnapsackInstance


@dataclass
class SolverResult:
    """Chuẩn đối tượng kết quả trả về cho mọi thuật toán giải 0-1 Knapsack."""
    algorithm_name: str
    best_value: int
    total_weight: int
    selected_items: List[int]           # Danh sách ID gốc của các vật phẩm được chọn
    exec_time: float                    # Thời gian thực thi (giây)
    convergence_history: List[int] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    solution: List[int] = field(default_factory=list)  # Vector nhị phân x (tùy chọn)


class BaseSolver(ABC):
    """Lớp trừu tượng định nghĩa chuẩn đầu vào/ra cho các thuật toán."""

    @abstractmethod
    def solve(self, instance: KnapsackInstance, **kwargs) -> SolverResult:
        """
        Giải bài toán 0-1 Knapsack từ đối tượng KnapsackInstance.
        """
        pass