"""
Improved Binary WOA (IBWOA) cho bài toán 0-1 Knapsack (issue #26).

Kết quả issue #16 cho thấy Binary WOA gốc có hai điểm yếu:
    - Hội tụ sớm: thường ngừng cải thiện từ vòng 8 đến 18 dù tổng số vòng là 100.
    - Kết quả tốt phần lớn nhờ bước sửa nghiệm, cơ chế cập nhật vị trí đóng góp ít.

Lớp ImprovedBinaryWOASolver giữ nguyên cơ chế cập nhật vị trí của WOA và cho phép
bật/tắt độc lập ba cơ chế cải tiến để thực nghiệm xem cơ chế nào thật sự hiệu quả:

    1. v_shaped        : hàm chuyển hình chữ V, T(dx) = |tanh(dx)|.
                         Thay vì quyết định lại toàn bộ bit mỗi vòng như sigmoid,
                         hàm V cho xác suất LẬT bit hiện tại. dx là bước dịch chuyển
                         của con cá voi trong vòng này (vị trí mới - vị trí cũ),
                         tương tự vận tốc trong Binary PSO, nên bước nhỏ thì giữ bit.
    2. two_stage_repair: sửa nghiệm hai giai đoạn theo tỉ số v/w.
                         Giai đoạn DROP bỏ vật tỉ số thấp đến khi hợp lệ,
                         giai đoạn ADD thêm vật tỉ số cao còn vừa túi.
    3. nonlinear_mutation: a giảm phi tuyến a = 2(1 - (t/T)^2) để kéo dài giai đoạn
                         khám phá, kèm đột biến lật bit với xác suất mutation_rate
                         (mặc định 1/n) giống toán tử đột biến của giải thuật di truyền.

Bốn biến thể theo issue #26 được tạo sẵn bằng build_ibwoa_variants():
    IBWOA-1: chỉ V-shaped transfer function
    IBWOA-2: chỉ two-stage repair
    IBWOA-3: chỉ nonlinear convergence + mutation
    IBWOA-4: kết hợp cả ba
Thêm IBWOA-5 (Two-stage Repair + Nonlinear + Mutation, bỏ V-shaped) để trả lời câu hỏi
"kết hợp tất cả có phải tốt nhất không" của issue #26.
Khi tắt cả ba cơ chế, thuật toán tương đương Binary WOA gốc.
"""

import time
from typing import Dict, List, Optional

import numpy as np

from algorithms.base_solver import BaseSolver, SolverResult
from knapsack.problem__0_1 import KnapsackInstance

LOWER_BOUND = -6.0
UPPER_BOUND = 6.0


class ImprovedBinaryWOASolver(BaseSolver):
    """Binary WOA có thể bật/tắt từng cơ chế cải tiến."""

    def __init__(
        self,
        population_size: int = 30,
        max_iterations: int = 100,
        b: float = 1.0,
        seed: Optional[int] = None,
        v_shaped: bool = False,
        two_stage_repair: bool = False,
        nonlinear_mutation: bool = False,
        mutation_rate: Optional[float] = None,
        name: Optional[str] = None,
    ):
        if population_size < 2:
            raise ValueError("population_size must be at least 2.")
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1.")
        if b <= 0:
            raise ValueError("b must be positive.")
        if mutation_rate is not None and not 0.0 <= mutation_rate <= 1.0:
            raise ValueError("mutation_rate must be between 0 and 1.")

        self.population_size = population_size
        self.max_iterations = max_iterations
        self.b = b
        self.seed = seed
        self.v_shaped = v_shaped
        self.two_stage_repair = two_stage_repair
        self.nonlinear_mutation = nonlinear_mutation
        self.mutation_rate = mutation_rate
        self.name = name or self._default_name()

    # ------------------------------------------------------------------
    # Tên thuật toán
    # ------------------------------------------------------------------

    def _default_name(self) -> str:
        parts = []
        if self.v_shaped:
            parts.append("V-shaped")
        if self.two_stage_repair:
            parts.append("Two-stage Repair")
        if self.nonlinear_mutation:
            parts.append("Nonlinear + Mutation")
        return "Improved Binary WOA" + (f" ({', '.join(parts)})" if parts else "")

    # ------------------------------------------------------------------
    # Hàm chuyển
    # ------------------------------------------------------------------

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        """Hàm chữ S: xác suất bit bằng 1."""
        x = np.clip(x, -60, 60)
        return 1.0 / (1.0 + np.exp(-x))

    @staticmethod
    def _v_transfer(x: np.ndarray) -> np.ndarray:
        """Hàm chữ V: xác suất lật bit hiện tại."""
        return np.abs(np.tanh(x))

    def _to_binary(
        self,
        new_position: np.ndarray,
        old_position: np.ndarray,
        old_solution: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Đổi vị trí thực sang chuỗi bit theo hàm chuyển đang dùng."""
        if self.v_shaped:
            flip = rng.random(len(new_position)) < self._v_transfer(new_position - old_position)
            return np.where(flip, 1 - old_solution, old_solution).astype(np.int8)
        return (rng.random(len(new_position)) < self._sigmoid(new_position)).astype(np.int8)

    # ------------------------------------------------------------------
    # Đột biến và sửa nghiệm
    # ------------------------------------------------------------------

    def _mutate(self, solution: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
        """Lật mỗi bit với xác suất rate."""
        flip = rng.random(len(solution)) < rate
        return np.where(flip, 1 - solution, solution).astype(np.int8)

    def _repair(
        self,
        solution: np.ndarray,
        instance: KnapsackInstance,
        order_asc: np.ndarray,
        order_desc: np.ndarray,
    ) -> np.ndarray:
        """
        Giai đoạn DROP: bỏ vật có tỉ số v/w thấp nhất cho tới khi không vượt sức chứa
        (giống Binary WOA gốc).
        Giai đoạn ADD (chỉ khi bật two_stage_repair): duyệt vật theo tỉ số v/w giảm dần,
        thêm mọi vật chưa chọn mà vẫn còn vừa túi.
        """
        solution = solution.copy()
        load = int(np.dot(instance.w, solution))

        if load > instance.C:
            for idx in order_asc:
                if load <= instance.C:
                    break
                if solution[idx]:
                    solution[idx] = 0
                    load -= int(instance.w[idx])

        if self.two_stage_repair:
            for idx in order_desc:
                if not solution[idx] and load + instance.w[idx] <= instance.C:
                    solution[idx] = 1
                    load += int(instance.w[idx])

        return solution

    # ------------------------------------------------------------------
    # Giải
    # ------------------------------------------------------------------

    def solve(self, instance: KnapsackInstance, timeout: Optional[float] = 60.0) -> SolverResult:
        start_time = time.perf_counter()
        rng = np.random.default_rng(self.seed)

        n = instance.n
        pop = self.population_size
        mutation_rate = 0.0
        if self.nonlinear_mutation:
            mutation_rate = self.mutation_rate if self.mutation_rate is not None else 1.0 / n

        # Thứ tự vật theo tỉ số giá trị/trọng lượng (ổn định khi bằng nhau).
        ratios = instance.v / instance.w
        order_asc = np.argsort(ratios, kind="stable")      # dùng cho giai đoạn DROP
        order_desc = np.argsort(-ratios, kind="stable")    # dùng cho giai đoạn ADD

        positions = rng.uniform(LOWER_BOUND, UPPER_BOUND, size=(pop, n))
        solutions = np.zeros((pop, n), dtype=np.int8)

        best_value = 0
        best_weight = 0
        best_selection = np.zeros(n, dtype=np.int8)
        best_position = positions[0].copy()

        evaluations = 0
        for i in range(pop):
            sol = (rng.random(n) < self._sigmoid(positions[i])).astype(np.int8)
            sol = self._repair(sol, instance, order_asc, order_desc)
            solutions[i] = sol
            value = instance.value(sol)
            evaluations += 1
            if value > best_value:
                best_value, best_weight = value, instance.weight(sol)
                best_selection, best_position = sol.copy(), positions[i].copy()

        convergence_history: List[int] = [int(best_value)]
        last_improvement = 0
        iterations_completed = 0
        timed_out = False

        for t in range(self.max_iterations):
            if timeout is not None and time.perf_counter() - start_time >= timeout:
                timed_out = True
                break

            if self.nonlinear_mutation:
                a = 2.0 * (1.0 - (t / self.max_iterations) ** 2)
            else:
                a = 2.0 - 2.0 * t / self.max_iterations

            improved = False
            for i in range(pop):
                if timeout is not None and time.perf_counter() - start_time >= timeout:
                    timed_out = True
                    break

                r1, r2 = rng.random(), rng.random()
                A = 2.0 * a * r1 - a
                C = 2.0 * r2
                p = rng.random()
                l = rng.uniform(-1.0, 1.0)
                current = positions[i].copy()

                if p < 0.5:
                    if abs(A) < 1:
                        D = np.abs(C * best_position - current)
                        new_position = best_position - A * D
                    else:
                        rand_pos = positions[rng.integers(0, pop)]
                        D = np.abs(C * rand_pos - current)
                        new_position = rand_pos - A * D
                else:
                    D = np.abs(best_position - current)
                    new_position = D * np.exp(self.b * l) * np.cos(2.0 * np.pi * l) + best_position

                new_position = np.clip(new_position, LOWER_BOUND, UPPER_BOUND)

                sol = self._to_binary(new_position, current, solutions[i], rng)
                if mutation_rate > 0:
                    sol = self._mutate(sol, mutation_rate, rng)
                sol = self._repair(sol, instance, order_asc, order_desc)

                positions[i] = new_position
                solutions[i] = sol

                value = instance.value(sol)
                evaluations += 1
                if value > best_value:
                    best_value, best_weight = value, instance.weight(sol)
                    best_selection, best_position = sol.copy(), new_position.copy()
                    improved = True

            if timed_out:
                break

            iterations_completed += 1
            if improved:
                last_improvement = iterations_completed
            convergence_history.append(int(best_value))

        return SolverResult(
            algorithm_name=self.name,
            best_value=int(best_value),
            total_weight=int(best_weight),
            selected_items=instance.selected_ids(best_selection),
            exec_time=time.perf_counter() - start_time,
            convergence_history=convergence_history,
            metadata={
                "population_size": self.population_size,
                "max_iterations": self.max_iterations,
                "iterations_completed": iterations_completed,
                "last_improvement_iteration": last_improvement,
                "b": self.b,
                "seed": self.seed,
                "v_shaped": self.v_shaped,
                "two_stage_repair": self.two_stage_repair,
                "nonlinear_mutation": self.nonlinear_mutation,
                "mutation_rate": mutation_rate,
                "evaluations": evaluations,
                "timed_out": timed_out,
                "timeout_limit": timeout,
            },
            solution=best_selection.astype(int).tolist(),
        )


def build_ibwoa_variants(
    population_size: int = 30,
    max_iterations: int = 100,
    seed: Optional[int] = None,
) -> Dict[str, ImprovedBinaryWOASolver]:
    """Tạo 4 biến thể IBWOA theo issue #26 và biến thể bổ sung IBWOA-5."""
    common = dict(population_size=population_size, max_iterations=max_iterations, seed=seed)
    return {
        "IBWOA-1 V-shaped": ImprovedBinaryWOASolver(
            v_shaped=True, name="IBWOA-1 V-shaped", **common),
        "IBWOA-2 Two-stage Repair": ImprovedBinaryWOASolver(
            two_stage_repair=True, name="IBWOA-2 Two-stage Repair", **common),
        "IBWOA-3 Nonlinear + Mutation": ImprovedBinaryWOASolver(
            nonlinear_mutation=True, name="IBWOA-3 Nonlinear + Mutation", **common),
        "IBWOA-4 Combined": ImprovedBinaryWOASolver(
            v_shaped=True, two_stage_repair=True, nonlinear_mutation=True,
            name="IBWOA-4 Combined", **common),
        "IBWOA-5 Repair + Nonlinear": ImprovedBinaryWOASolver(
            two_stage_repair=True, nonlinear_mutation=True,
            name="IBWOA-5 Repair + Nonlinear", **common),
    }
