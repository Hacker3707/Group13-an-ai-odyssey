import json
import os
from algorithms.backtracking import OriginalBacktrackingSolver


def load_dataset(file_path: str) -> dict:
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_unit_tests():
    solver = OriginalBacktrackingSolver()
    test_files = [
        "data/datasets/small_n10_uncorrelated.json",
        "data/datasets/small_n10_weakly_correlated.json",
        "data/datasets/medium_n20_strongly_correlated.json",
    ]

    print("=== KIỂM THỬ ORIGINAL BACKTRACKING ===\n")
    for path in test_files:
        if not os.path.exists(path):
            print(f"[Bỏ qua] Không tìm thấy file: {path}")
            continue

        data = load_dataset(path)
        result = solver.solve(data["items"], data["capacity"], timeout=30.0)
        expected = data.get("optimal_value")

        status = "PASS" if (expected is None or result.best_value == expected) else "FAIL"
        print(f"Dataset : {data['name']} (n={data['n_items']}, W={data['capacity']})")
        print(f"Kết quả : Z = {result.best_value} (Chuẩn: {expected}) -> [{status}]")
        print(f"Trọng lượng: {result.total_weight}/{data['capacity']}")
        print(f"Vật phẩm: {result.selected_items}")
        print(f"Thời gian: {result.exec_time:.6f}s | Số nút duyệt: {result.metadata['nodes_visited']:,}")
        print("-" * 55)


if __name__ == "__main__":
    run_unit_tests()