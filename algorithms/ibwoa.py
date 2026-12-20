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
    3. nonlinear_convergence: a giảm phi tuyến a = 2(1 - (t/T)^2).
    4. cosine_convergence  : a giảm theo cosine a = 1 + cos(pi * t/T).
    5. bit_mutation        : đột biến lật bit với xác suất mutation_rate (mặc định 1/n).
                         Hai cơ chế này độc lập để có thể đo riêng đóng góp của từng cơ chế.

Ba cơ chế bổ sung (đề xuất thêm sau thực nghiệm #26, thử trên nền IBWOA-5):

    5. restart_after   : khởi tạo lại ngẫu nhiên một nửa đàn khi lời giải tốt nhất đứng yên
                         restart_after vòng liên tiếp, để đàn lấy lại độ đa dạng.
    6. local_search    : leo đồi (hill climbing) trên lời giải tốt nhất mỗi khi nó đổi:
                         thử đổi 1 vật đang chọn lấy 1 vật chưa chọn (swap 1-1) sao cho
                         tổng giá trị tăng mà vẫn vừa túi, lặp tới khi không còn bước tốt hơn.
                         Hai bước phụ đi kèm, bật tắt riêng được (mặc định bật cả hai,
                         đúng như phiên bản gộp trước đây):
         local_search_fill : sau mỗi lần swap, thêm vật v/w cao còn vừa túi.
         local_search_align: khi leo đồi tìm ra nghiệm tốt hơn, chỉnh vị trí thực
                             của con đầu đàn theo nghiệm mới.
    7. vector_coefficients: A và C là vector (mỗi chiều một giá trị ngẫu nhiên) thay vì số,
                         mỗi chiều tự chọn vây mồi hay khám phá theo |A_j| < 1
                         (cơ chế vector-coefficient được tích hợp trong IBWOA).
    8. best_elitism     : bảo toàn nghiệm tốt nhất toàn cục trong quần thể; sau mỗi vòng,
                         nếu quần thể không còn cá thể đạt best_value thì thay cá thể
                         có fitness thấp nhất bằng nghiệm tốt nhất đã tìm được.

Bốn biến thể theo issue #26 được tạo sẵn bằng build_ibwoa_variants():
    IBWOA-1: chỉ V-shaped transfer function
    IBWOA-2: chỉ two-stage repair
    IBWOA-3A: chỉ nonlinear convergence
    IBWOA-3B: chỉ bit mutation
    IBWOA-3C: nonlinear convergence + bit mutation
    IBWOA-4: kết hợp V-shaped + repair + nonlinear convergence + mutation
Thêm IBWOA-5 (Two-stage Repair + Nonlinear Convergence + Mutation, bỏ V-shaped) để trả lời câu hỏi
"kết hợp tất cả có phải tốt nhất không" của issue #26.
Khi tắt cả ba cơ chế, thuật toán tương đương Binary WOA gốc.
"""

import math
import time
from typing import Dict, List, Optional, Tuple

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
        random_key: bool = False,
        random_key_ratio: bool = False,
        two_stage_repair: bool = False,
        nonlinear_convergence: bool = False,
        cosine_convergence: bool = False,
        bit_mutation: bool = False,
        nonlinear_mutation: Optional[bool] = None,  # tương thích code cũ
        mutation_rate: Optional[float] = None,
        restart_after: Optional[int] = None,
        restart_fraction: float = 0.5,
        local_search: bool = False,
        local_search_passes: int = 20,
        local_search_fill: bool = True,
        local_search_align: bool = True,
        vector_coefficients: bool = False,
        best_elitism: bool = False,
        chaotic_initialization: bool = False,
        opposition_initialization: bool = False,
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
        if restart_after is not None and restart_after < 1:
            raise ValueError("restart_after must be at least 1.")
        if not 0.0 < restart_fraction <= 1.0:
            raise ValueError("restart_fraction must be in (0, 1].")
        if local_search_passes < 1:
            raise ValueError("local_search_passes must be at least 1.")
        if v_shaped and random_key:
            raise ValueError("V-shaped và Random-key là hai cách giải mã khác nhau, chỉ bật một.")

        self.population_size = population_size
        self.max_iterations = max_iterations
        self.b = b
        self.seed = seed
        self.v_shaped = v_shaped
        self.random_key = random_key
        self.random_key_ratio = random_key_ratio
        self.two_stage_repair = two_stage_repair
        # Tham số cũ nonlinear_mutation=True sẽ bật cả hai cơ chế như phiên bản trước.
        if nonlinear_mutation is not None:
            nonlinear_convergence = bool(nonlinear_mutation)
            bit_mutation = bool(nonlinear_mutation)
        self.nonlinear_convergence = nonlinear_convergence
        self.cosine_convergence = cosine_convergence
        self.bit_mutation = bit_mutation
        self.mutation_rate = mutation_rate
        self.restart_after = restart_after
        self.restart_fraction = restart_fraction
        self.local_search = local_search
        self.local_search_passes = local_search_passes
        self.local_search_fill = local_search_fill
        self.local_search_align = local_search_align
        self.vector_coefficients = vector_coefficients
        self.best_elitism = best_elitism
        self.chaotic_initialization = chaotic_initialization
        self.opposition_initialization = opposition_initialization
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
        if self.nonlinear_convergence:
            parts.append("Nonlinear Convergence")
        if self.cosine_convergence:
            parts.append("Cosine Convergence")
        if self.bit_mutation:
            parts.append("Bit Mutation")
        if self.restart_after:
            parts.append("Restart")
        if self.local_search:
            extras = [label for on, label in ((self.local_search_fill, "Fill"),
                                              (self.local_search_align, "Align")) if not on]
            parts.append("Local Search" + (f" without {' & '.join(extras)}" if extras else ""))
        if self.vector_coefficients:
            parts.append("Vector Coefficients")
        if self.best_elitism:
            parts.append("Best Elitism")
        if self.random_key:
            parts.insert(0, "Random-key + v/w" if self.random_key_ratio else "Random-key")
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

    def _random_key_decode(self, position: np.ndarray, instance: KnapsackInstance) -> np.ndarray:
        """
        Random-key: vị trí thực là độ ưu tiên. Xét đồ vật theo độ ưu tiên giảm dần,
        cho vào túi mọi vật còn vừa. Nghiệm luôn hợp lệ và không thêm được vật nào nữa.
        Độ ưu tiên là chính vị trí, hoặc (v/w) · sigmoid(vị trí) khi bật random_key_ratio.
        """
        w, cap = instance.w, instance.C
        if self.random_key_ratio:
            position = (instance.v / w) * self._sigmoid(position)
        sol = np.zeros(len(position), dtype=np.int8)
        load = 0
        min_w = int(w.min())
        for idx in np.argsort(-position, kind="stable"):
            if load + w[idx] <= cap:
                sol[idx] = 1
                load += int(w[idx])
                if cap - load < min_w:
                    break
        return sol

    def _decode_fresh(self, position: np.ndarray, instance: KnapsackInstance,
                      rng: np.random.Generator) -> np.ndarray:
        """Giải mã một vị trí mới sinh (khởi tạo, Restart): random-key hoặc sigmoid."""
        if self.random_key:
            return self._random_key_decode(position, instance)
        return (rng.random(len(position)) < self._sigmoid(position)).astype(np.int8)

    def _to_binary(
        self,
        new_position: np.ndarray,
        old_position: np.ndarray,
        old_solution: np.ndarray,
        rng: np.random.Generator,
        instance: Optional[KnapsackInstance] = None,
    ) -> np.ndarray:
        """Đổi vị trí thực sang chuỗi bit theo cách giải mã đang dùng."""
        if self.random_key:
            return self._random_key_decode(new_position, instance)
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

    def _finish_move(
        self,
        i: int,
        new_position: np.ndarray,
        current: np.ndarray,
        positions: np.ndarray,
        solutions: np.ndarray,
        instance: KnapsackInstance,
        order_asc: np.ndarray,
        order_desc: np.ndarray,
        mutation_rate: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Kẹp vị trí, đổi sang nhị phân, đột biến, sửa nghiệm rồi lưu lại cho con cá voi i."""
        new_position = np.clip(new_position, LOWER_BOUND, UPPER_BOUND)
        sol = self._to_binary(new_position, current, solutions[i], rng, instance)
        if mutation_rate > 0:
            sol = self._mutate(sol, mutation_rate, rng)
        positions[i] = new_position
        solutions[i] = self._repair(sol, instance, order_asc, order_desc)
        return new_position

    def _hill_climb(
        self,
        solution: np.ndarray,
        instance: KnapsackInstance,
        order_desc: np.ndarray,
    ) -> tuple:
        """
        Leo đồi bằng bước đổi 1-1: bỏ 1 vật đang chọn, thêm 1 vật chưa chọn.
        Mỗi lượt chọn cặp đổi làm tổng giá trị tăng nhiều nhất mà vẫn vừa túi,
        sau đó (nếu bật local_search_fill) lấp chỗ trống bằng vật có tỉ số v/w cao.
        Dừng khi không còn bước tốt hơn.
        Trả về (lời giải mới, số bước đổi đã làm, số cặp swap đã kiểm tra).
        """
        solution = solution.copy()
        w, v, cap = instance.w, instance.v, instance.C
        load = int(np.dot(w, solution))
        moves = 0
        candidate_checks = 0

        for _ in range(self.local_search_passes):
            selected = np.flatnonzero(solution == 1)
            unselected = np.flatnonzero(solution == 0)
            if len(selected) == 0 or len(unselected) == 0:
                break

            slack = cap - load
            fits = w[unselected][None, :] <= slack + w[selected][:, None]
            gain = np.where(fits, v[unselected][None, :] - v[selected][:, None], 0)
            candidate_checks += int(gain.size)
            k = int(np.argmax(gain))
            if gain.flat[k] <= 0:
                break

            out_idx = selected[k // len(unselected)]
            in_idx = unselected[k % len(unselected)]
            solution[out_idx], solution[in_idx] = 0, 1
            load += int(w[in_idx] - w[out_idx])
            moves += 1

            if self.local_search_fill:
                for idx in order_desc:
                    if not solution[idx] and load + w[idx] <= cap:
                        solution[idx] = 1
                        load += int(w[idx])

        return solution, moves, candidate_checks

    @staticmethod
    def _align_position(position: np.ndarray, solution: np.ndarray) -> np.ndarray:
        """Chỉnh vị trí thực để khi giải mã bằng sigmoid sẽ ra gần đúng chuỗi bit đã cải thiện."""
        magnitude = np.maximum(np.abs(position), 2.0)
        return np.where(solution == 1, magnitude, -magnitude)

    # ------------------------------------------------------------------
    # Giải
    # ------------------------------------------------------------------

    def solve(self, instance: KnapsackInstance, timeout: Optional[float] = 60.0) -> SolverResult:
        start_time = time.perf_counter()
        rng = np.random.default_rng(self.seed)

        n = instance.n
        pop = self.population_size
        mutation_rate = 0.0
        if self.bit_mutation:
            mutation_rate = self.mutation_rate if self.mutation_rate is not None else 1.0 / n

        # Thứ tự vật theo tỉ số giá trị/trọng lượng (ổn định khi bằng nhau).
        ratios = instance.v / instance.w
        order_asc = np.argsort(ratios, kind="stable")      # dùng cho giai đoạn DROP
        order_desc = np.argsort(-ratios, kind="stable")    # dùng cho giai đoạn ADD

        positions, solutions, fitness_values = _initialize_population(
            self,
            instance,
            order_asc,
            order_desc,
            rng,
        )

        initial_best = int(np.argmax(fitness_values))
        best_selection = solutions[initial_best].copy()
        best_value = int(fitness_values[initial_best])
        best_weight = instance.weight(best_selection)
        best_position = positions[initial_best].copy()
        evaluations = 2 * pop if self.opposition_initialization else pop

        ls_moves = 0
        ls_candidate_checks = 0
        ls_fitness_evaluations = 0
        restarts = 0

        def improve_best_by_local_search():
            nonlocal best_value, best_weight, best_selection, best_position
            nonlocal ls_moves, ls_candidate_checks, ls_fitness_evaluations, evaluations
            new_sol, moves, checks = self._hill_climb(best_selection, instance, order_desc)
            ls_candidate_checks += checks
            if moves:
                candidate_value = instance.value(new_sol)
                ls_fitness_evaluations += 1
                evaluations += 1
            else:
                candidate_value = best_value
            if moves:
                ls_moves += moves
            if moves and candidate_value > best_value:
                best_selection = new_sol
                best_value, best_weight = candidate_value, instance.weight(new_sol)
                if self.local_search_align:
                    best_position = self._align_position(best_position, new_sol)
                return True
            return False

        if self.local_search:
            improve_best_by_local_search()

        convergence_history: List[int] = [int(best_value)]
        last_improvement = 0
        iterations_completed = 0
        stall = 0
        timed_out = False

        for t in range(self.max_iterations):
            if timeout is not None and time.perf_counter() - start_time >= timeout:
                timed_out = True
                break

            if self.cosine_convergence:
                progress = t / self.max_iterations
                a = 1.0 + math.cos(math.pi * progress)

            elif self.nonlinear_convergence:
                a = 2.0 * (
                    1.0 - (t / self.max_iterations) ** 2
                )

            else:
                a = 2.0 - (
                    2.0 * t / self.max_iterations
                )

            improved = False
            for i in range(pop):
                if timeout is not None and time.perf_counter() - start_time >= timeout:
                    timed_out = True
                    break

                current = positions[i].copy()

                if self.vector_coefficients:
                    A = 2.0 * a * rng.random(n) - a
                    C = 2.0 * rng.random(n)
                    p = rng.random()
                    l = rng.uniform(-1.0, 1.0)
                    if p < 0.5:
                        other = int(rng.integers(0, pop - 1))
                        rand_pos = positions[other + (other >= i)]
                        encircle = best_position - A * np.abs(C * best_position - current)
                        explore = rand_pos - A * np.abs(C * rand_pos - current)
                        new_position = np.where(np.abs(A) < 1, encircle, explore)
                    else:
                        D = np.abs(best_position - current)
                        new_position = D * np.exp(self.b * l) * np.cos(2.0 * np.pi * l) + best_position
                    new_position = self._finish_move(
                        i, new_position, current, positions, solutions, instance,
                        order_asc, order_desc, mutation_rate, rng)
                    value = instance.value(solutions[i])
                    fitness_values[i] = value
                    evaluations += 1
                    if value > best_value:
                        best_value, best_weight = value, instance.weight(solutions[i])
                        best_selection, best_position = solutions[i].copy(), new_position.copy()
                        improved = True
                    continue

                r1, r2 = rng.random(), rng.random()
                A = 2.0 * a * r1 - a
                C = 2.0 * r2
                p = rng.random()
                l = rng.uniform(-1.0, 1.0)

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

                sol = self._to_binary(new_position, current, solutions[i], rng, instance)
                if mutation_rate > 0:
                    sol = self._mutate(sol, mutation_rate, rng)
                sol = self._repair(sol, instance, order_asc, order_desc)

                positions[i] = new_position
                solutions[i] = sol

                value = instance.value(sol)
                fitness_values[i] = value
                evaluations += 1
                if value > best_value:
                    best_value, best_weight = value, instance.weight(sol)
                    best_selection, best_position = sol.copy(), new_position.copy()
                    improved = True

            if timed_out:
                break

            if self.local_search and improved:
                improve_best_by_local_search()

            stall = 0 if improved else stall + 1
            if self.restart_after and stall >= self.restart_after:
                count = max(1, int(round(pop * self.restart_fraction)))
                for k in rng.choice(pop, size=count, replace=False):
                    positions[k] = rng.uniform(LOWER_BOUND, UPPER_BOUND, size=n)
                    sol = self._decode_fresh(positions[k], instance, rng)
                    solutions[k] = self._repair(sol, instance, order_asc, order_desc)
                    value = instance.value(solutions[k])
                    fitness_values[k] = value
                    evaluations += 1
                    if value > best_value:
                        best_value, best_weight = value, instance.weight(solutions[k])
                        best_selection, best_position = solutions[k].copy(), positions[k].copy()
                        improved = True
                if improved and self.local_search:
                    improve_best_by_local_search()
                restarts += 1
                stall = 0

            # BEST ELITISM:
            # Giữ nghiệm tốt nhất toàn cục trong quần thể. Nếu không còn cá thể
            # nào có fitness bằng best_value (ví dụ cá thể đó bị cập nhật hoặc
            # bị restart ghi đè), thay cá thể tệ nhất bằng nghiệm tốt nhất.
            if self.best_elitism and int(np.max(fitness_values)) < best_value:
                worst_idx = int(np.argmin(fitness_values))
                solutions[worst_idx] = best_selection.copy()
                positions[worst_idx] = best_position.copy()
                fitness_values[worst_idx] = best_value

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
                "nonlinear_convergence": self.nonlinear_convergence,
                "cosine_convergence": self.cosine_convergence,
                "bit_mutation": self.bit_mutation,
                "mutation_rate": mutation_rate,
                "restart_after": self.restart_after,
                "restart_fraction": self.restart_fraction,
                "restarts": restarts,
                "local_search": self.local_search,
                "local_search_passes": self.local_search_passes,
                "random_key": self.random_key,
                "random_key_ratio": self.random_key_ratio,
                "local_search_fill": self.local_search_fill,
                "local_search_align": self.local_search_align,
                "local_search_moves": ls_moves,
                "local_search_candidate_checks": ls_candidate_checks,
                "local_search_fitness_evaluations": ls_fitness_evaluations,
                "vector_coefficients": self.vector_coefficients,
                "best_elitism": self.best_elitism,
                "chaotic_initialization": self.chaotic_initialization,
                "opposition_initialization": self.opposition_initialization,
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
        "IBWOA-3A Nonlinear Convergence": ImprovedBinaryWOASolver(
            nonlinear_convergence=True, name="IBWOA-3A Nonlinear Convergence", **common),
        "IBWOA-3B Bit Mutation": ImprovedBinaryWOASolver(
            bit_mutation=True, name="IBWOA-3B Bit Mutation", **common),
        "IBWOA-3C Nonlinear + Mutation": ImprovedBinaryWOASolver(
            nonlinear_convergence=True, bit_mutation=True,
            name="IBWOA-3C Nonlinear + Mutation", **common),
        "IBWOA-4 Combined": ImprovedBinaryWOASolver(
            v_shaped=True, two_stage_repair=True, nonlinear_convergence=True, bit_mutation=True,
            name="IBWOA-4 Combined", **common),
        "IBWOA-5 Repair + Nonlinear + Mutation": ImprovedBinaryWOASolver(
            two_stage_repair=True, nonlinear_convergence=True, bit_mutation=True,
            name="IBWOA-5 Repair + Nonlinear + Mutation", **common),
    }


def build_extra_variants(
    population_size: int = 30,
    max_iterations: int = 100,
    seed: Optional[int] = None,
) -> Dict[str, ImprovedBinaryWOASolver]:
    """Các biến thể bổ sung, xây trên IBWOA-5 (Two-stage Repair + Nonlinear + Mutation)."""
    base = dict(population_size=population_size, max_iterations=max_iterations, seed=seed,
                two_stage_repair=True, nonlinear_convergence=True, bit_mutation=True)
    return {
        "IBWOA-6 Restart": ImprovedBinaryWOASolver(
            restart_after=15, name="IBWOA-6 Restart", **base),
        "IBWOA-7 Local Search": ImprovedBinaryWOASolver(
            local_search=True, name="IBWOA-7 Local Search", **base),
        "IBWOA-8 Vector Coefficients": ImprovedBinaryWOASolver(
            vector_coefficients=True, name="IBWOA-8 Vector Coefficients", **base),
        "IBWOA-9 Restart + Local Search": ImprovedBinaryWOASolver(
            restart_after=15, local_search=True, name="IBWOA-9 Restart + Local Search", **base),
        "IBWOA-10 Best Elitism": ImprovedBinaryWOASolver(
            best_elitism=True, name="IBWOA-10 Best Elitism", **base),
    }


def summarize_solver_runs(results: List[SolverResult], optimal_value: int) -> Dict[str, Optional[float]]:
    """Tổng hợp nhiều lần chạy của một thuật toán trên cùng một instance.

    Gap được tính theo tỷ lệ: (optimal_value - best_value) / optimal_value.
    Standard deviation dùng sample standard deviation (ddof=1); nếu chỉ có
    một lần chạy thì std = 0. Hàm này không tự tìm nghiệm tối ưu tham chiếu.
    """
    if not results:
        raise ValueError("results must contain at least one SolverResult.")
    if optimal_value < 0:
        raise ValueError("optimal_value must be non-negative.")

    values = np.asarray([float(r.best_value) for r in results], dtype=float)
    times = np.asarray([float(r.exec_time) for r in results], dtype=float)
    metadata = [getattr(r, "metadata", {}) or {} for r in results]

    evaluations = [float(m.get("evaluations", 0)) for m in metadata]
    local_search_moves = [float(m.get("local_search_moves", 0)) for m in metadata]
    local_search_checks = [float(m.get("local_search_candidate_checks", 0)) for m in metadata]
    # Với thuật toán Backtracking/Branch-and-Bound, solver cần ghi nodes_visited
    # vào metadata; IBWOA không có số nút tìm kiếm nên giá trị này là None.
    node_counts = [m.get("nodes_visited") for m in metadata]
    valid_nodes = [float(x) for x in node_counts if x is not None]

    gaps = ((optimal_value - values) / optimal_value) if optimal_value > 0 else np.zeros_like(values)
    return {
        "runs": int(len(results)),
        "optimal_value": int(optimal_value),
        "best_value": float(np.max(values)),
        "mean_value": float(np.mean(values)),
        "std_value": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "optimal_rate": float(np.mean(np.isclose(values, optimal_value))),
        "mean_gap": float(np.mean(gaps)),
        "mean_time": float(np.mean(times)),
        "mean_fitness_evaluations": float(np.mean(evaluations)),
        "mean_local_search_moves": float(np.mean(local_search_moves)),
        "mean_local_search_candidate_checks": float(np.mean(local_search_checks)),
        "mean_backtracking_nodes": float(np.mean(valid_nodes)) if valid_nodes else None,
    }

def _logistic_initialization(
    pop: int,
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Sinh quần thể vị trí ban đầu bằng Logistic Map.
    Trả về ma trận positions có kích thước (pop, n).
    """

    total = pop * n

    # Giá trị khởi đầu ngẫu nhiên trong (0, 1)
    z = rng.uniform(0.1, 0.9)

    # Bỏ qua một số bước đầu để giảm ảnh hưởng
    # của giá trị khởi tạo ban đầu.
    for _ in range(20):
        z = 4.0 * z * (1.0 - z)

    chaotic_values = np.empty(total, dtype=float)

    for i in range(total):
        z = 4.0 * z * (1.0 - z)
        chaotic_values[i] = z

    chaotic_values = chaotic_values.reshape(pop, n)

    positions = (
        LOWER_BOUND
        + (UPPER_BOUND - LOWER_BOUND) * chaotic_values
    )

    return positions

def _initialize_population(
    solver: ImprovedBinaryWOASolver,
    instance: KnapsackInstance,
    order_asc: np.ndarray,
    order_desc: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pop = solver.population_size
    n = instance.n

    # 1. Sinh vị trí gốc
    if solver.chaotic_initialization:
        base_positions = _logistic_initialization(pop, n, rng)
    else:
        base_positions = rng.uniform(
            LOWER_BOUND,
            UPPER_BOUND,
            size=(pop, n),
        )

    base_solutions = []

    # 2. Giải mã và Repair nghiệm gốc
    for i in range(pop):
        sol = solver._decode_fresh(base_positions[i], instance, rng)

        sol = solver._repair(
            sol,
            instance,
            order_asc,
            order_desc,
        )

        base_solutions.append(sol)

    base_solutions = np.asarray(
        base_solutions,
        dtype=np.int8,
    )

    # Nếu không bật OBL thì trả về quần thể gốc
    if not solver.opposition_initialization:
        positions = base_positions.copy()
        solutions = base_solutions

    else:
        # 3. Sinh nghiệm đối lập
        opposite_solutions = 1 - base_solutions

        # 4. Repair nghiệm đối lập
        for i in range(pop):
            opposite_solutions[i] = solver._repair(
                opposite_solutions[i],
                instance,
                order_asc,
                order_desc,
            )

        # 5. Kết hợp hai nhóm
        all_solutions = np.vstack([
            base_solutions,
            opposite_solutions,
        ])

        # 6. Đồng bộ vị trí thực với nghiệm nhị phân
        opposite_positions = np.vstack([
            solver._align_position(base_positions[i], opposite_solutions[i])
            for i in range(pop)
        ])

        all_positions = np.vstack([
            base_positions,
            opposite_positions,
        ])

        # 7. Đánh giá fitness
        all_fitness = np.asarray([
            instance.value(sol)
            for sol in all_solutions
        ], dtype=np.int64)

        # 8. Chọn Top Population
        selected_indices = np.argsort(
            -all_fitness,
            kind="stable",
        )[:pop]

        solutions = all_solutions[selected_indices].copy()
        positions = all_positions[selected_indices].copy()
        fitness_values = all_fitness[selected_indices].copy()

    if not solver.opposition_initialization:
        fitness_values = np.asarray([
            instance.value(sol)
            for sol in solutions
        ], dtype=np.int64)

    return positions, solutions, fitness_values
