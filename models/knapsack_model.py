import json
from pathlib import Path

from algorithms.backtracking import OriginalBacktrackingSolver
from knapsack.problem__0_1 import KnapsackInstance


class KnapsackModel:
    """Đọc dataset và thực thi thuật toán Backtracking."""

    def list_datasets(self, dataset_dir="data/datasets"):
        directory = Path(dataset_dir)
        if not directory.exists():
            return []
        return sorted(directory.glob("*.json"))

    def load_instance(self, file_path):
        with open(file_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        instance = KnapsackInstance.from_dict(data)
        return data.get("name", Path(file_path).name), instance, data.get("optimal_value")

    def run_backtracking(self, file_path, timeout=30.0):
        name, instance, expected = self.load_instance(file_path)

        solver = OriginalBacktrackingSolver()
        result = solver.solve(instance, timeout=timeout)

        feasible = instance.is_feasible(result.solution)
        passed = feasible and (
            expected is None or result.best_value == expected
        )

        return {
            "name": name,
            "n": instance.n,
            "capacity": instance.C,
            "expected": expected,
            "best_value": result.best_value,
            "total_weight": result.total_weight,
            "feasible": feasible,
            "passed": passed,
            "selected_items": result.selected_items,
            "solution": result.solution,
            "exec_time": result.exec_time,
            "nodes_visited": result.metadata["nodes_visited"],
        }
