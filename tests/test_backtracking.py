import json
import unittest
from pathlib import Path

from algorithms.backtracking import OriginalBacktrackingSolver
from knapsack.problem__0_1 import KnapsackInstance

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PROJECT_ROOT / "data" / "datasets"


class TestOriginalBacktrackingSolver(unittest.TestCase):
    def setUp(self):
        self.solver = OriginalBacktrackingSolver()

    def _assert_result_consistent(self, instance: KnapsackInstance, result):
        """Kiểm tra kết quả trả về khớp hoàn toàn với các hàm của KnapsackInstance."""
        self.assertTrue(instance.is_binary(result.solution))
        self.assertTrue(instance.is_feasible(result.solution))
        self.assertEqual(result.best_value, instance.value(result.solution))
        self.assertEqual(result.total_weight, instance.weight(result.solution))
        self.assertEqual(result.selected_items, instance.selected_ids(result.solution))
        self.assertLessEqual(result.total_weight, instance.C)
        self.assertGreaterEqual(result.exec_time, 0.0)

    def test_basic_optimal_with_custom_ids(self):
        instance = KnapsackInstance(
            w=[10, 20, 30],
            v=[60, 100, 120],
            C=50,
            ids=[101, 102, 103],
        )
        result = self.solver.solve(instance)

        self._assert_result_consistent(instance, result)
        self.assertEqual(result.best_value, 220)
        self.assertEqual(result.total_weight, 50)
        self.assertEqual(result.selected_items, [102, 103])
        self.assertEqual(result.solution, [0, 1, 1])
        self.assertFalse(result.metadata["timed_out"])

    def test_zero_capacity(self):
        instance = KnapsackInstance(w=[2, 3, 4], v=[10, 20, 30], C=0)
        result = self.solver.solve(instance)

        self._assert_result_consistent(instance, result)
        self.assertEqual(result.best_value, 0)
        self.assertEqual(result.total_weight, 0)
        self.assertEqual(result.selected_items, [])
        self.assertEqual(result.solution, [0, 0, 0])

    def test_all_items_exceed_capacity(self):
        instance = KnapsackInstance(w=[10, 15, 20], v=[50, 60, 70], C=5)
        result = self.solver.solve(instance)

        self._assert_result_consistent(instance, result)
        self.assertEqual(result.best_value, 0)
        self.assertEqual(result.selected_items, [])

    def test_all_items_fit(self):
        instance = KnapsackInstance(w=[3, 4, 5], v=[10, 20, 30], C=20, ids=[1, 2, 3])
        result = self.solver.solve(instance)

        self._assert_result_consistent(instance, result)
        self.assertEqual(result.best_value, 60)
        self.assertEqual(result.total_weight, 12)
        self.assertEqual(result.selected_items, [1, 2, 3])

    def test_zero_value_items(self):
        instance = KnapsackInstance(w=[2, 3, 4], v=[0, 15, 0], C=10, ids=[1, 2, 3])
        result = self.solver.solve(instance)

        self._assert_result_consistent(instance, result)
        self.assertEqual(result.best_value, 15)
        self.assertEqual(result.selected_items, [2])

    def test_single_item_fits_and_does_not_fit(self):
        inst_fit = KnapsackInstance(w=[5], v=[42], C=5, ids=[7])
        res_fit = self.solver.solve(inst_fit)
        self._assert_result_consistent(inst_fit, res_fit)
        self.assertEqual(res_fit.best_value, 42)
        self.assertEqual(res_fit.selected_items, [7])

        inst_no_fit = KnapsackInstance(w=[6], v=[42], C=5, ids=[7])
        res_no_fit = self.solver.solve(inst_no_fit)
        self._assert_result_consistent(inst_no_fit, res_no_fit)
        self.assertEqual(res_no_fit.best_value, 0)
        self.assertEqual(res_no_fit.selected_items, [])

    def test_ground_truth_json_datasets(self):
        dataset_names = [
            "small_n10_uncorrelated.json",
            "small_n10_weakly_correlated.json",
            "medium_n20_strongly_correlated.json",
        ]

        for filename in dataset_names:
            path = DATASETS_DIR / filename
            if not path.exists():
                self.skipTest(f"Không tìm thấy bộ dữ liệu: {path}")

            with self.subTest(dataset=filename):
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)

                instance = KnapsackInstance.from_dict(data)
                result = self.solver.solve(instance, timeout=30.0)

                self._assert_result_consistent(instance, result)
                self.assertFalse(result.metadata["timed_out"])
                self.assertEqual(result.best_value, data["optimal_value"])
                self.assertEqual(result.selected_items, data["optimal_items"])

    def test_timeout_safeguard(self):
        # n = 35 với sức chứa lớn để đảm bảo vượt quá ngưỡng timeout rất nhỏ
        n = 35
        instance = KnapsackInstance(
            w=[1] * n,
            v=list(range(1, n + 1)),
            C=18,
            ids=list(range(1, n + 1)),
        )
        result = self.solver.solve(instance, timeout=0.02)

        self._assert_result_consistent(instance, result)
        self.assertTrue(result.metadata["timed_out"])
        self.assertGreater(result.metadata["nodes_visited"], 0)

    def test_invalid_inputs_raise_errors(self):
        with self.assertRaises(TypeError):
            self.solver.solve({"items": [], "capacity": 10})

        instance = KnapsackInstance(w=[1], v=[1], C=1)
        with self.assertRaises(ValueError):
            self.solver.solve(instance, timeout=-1.0)


if __name__ == "__main__":
    unittest.main()