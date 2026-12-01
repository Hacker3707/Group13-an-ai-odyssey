import json
import os
from algorithms.backtracking import OriginalBacktrackingSolver
from knapsack.problem__0_1 import KnapsackInstance


def load_instance(file_path: str) -> tuple[str, KnapsackInstance, int | None]:
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    instance = KnapsackInstance.from_dict(data)
    return data.get("name", file_path), instance, data.get("optimal_value")


def run_unit_tests():
    solver = OriginalBacktrackingSolver()
    test_files = [
        "data/datasets/small_n10_uncorrelated.json",
        "data/datasets/small_n10_weakly_correlated.json",
        "data/datasets/medium_n20_strongly_correlated.json",
    ]

    print("=== KIỂM THỬ ORIGINAL BACKTRACKING VỚI KNAPSACK INSTANCE ===\n")
    for path in test_files:
        if not os.path.exists(path):
            print(f"[Bỏ qua] Không tìm thấy file: {path}")
            continue

        name, instance, expected = load_instance(path)
        result = solver.solve(instance, timeout=30.0)

        feasible = instance.is_feasible(result.solution)
        passed = feasible and (expected is None or result.best_value == expected)
        status = "PASS" if passed else "FAIL"

        print(f"Dataset    : {name} (n={instance.n}, C={instance.C})")
        print(f"Kết quả    : Z = {result.best_value} (Chuẩn: {expected}) -> [{status}]")
        print(f"Trọng lượng: {result.total_weight}/{instance.C} | Hợp lệ: {feasible}")
        print(f"Vật phẩm   : {result.selected_items}")
        print(f"Vector x   : {result.solution}")
        print(f"Thời gian  : {result.exec_time:.6f}s | Số nút duyệt: {result.metadata['nodes_visited']:,}")
        print("-" * 60)


if __name__ == "__main__":
    run_unit_tests()