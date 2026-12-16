import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QTextEdit

from views.main_window import MainWindow


class TestMainWindowResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = MainWindow()

    def test_hybrid_family_shows_selectable_hybrid_variants(self):
        from algorithms.ibwoa_btrack__combined import build_all_hybrid_variants

        self.window.algorithm_family_combo.setCurrentText(
            "Hybrid Backtracking + WOA"
        )

        self.assertEqual(
            self.window.HYBRID_VARIANTS,
            list(build_all_hybrid_variants()),
        )
        self.assertEqual(self.window.variant_stack.currentWidget(), self.window.variant_list)
        self.assertEqual(
            [self.window.variant_list.item(i).text()
             for i in range(self.window.variant_list.count())],
            self.window.HYBRID_VARIANTS,
        )
        self.assertEqual(self.window.run_button.text(), "Run Hybrid Experiment")
        self.window.select_all_variants.setChecked(True)
        self.assertEqual(
            self.window.selected_algorithm_variants(),
            self.window.HYBRID_VARIANTS,
        )
        self.window.dataset_combo.addItem("test dataset", "test.json")
        requested = []
        self.window.run_hybrid_requested.connect(lambda: requested.append(True))
        self.window.run_button.click()
        self.assertEqual(requested, [True])

    def test_batch_results_are_separated_by_variant_and_configuration(self):
        self.window.show_experiment_results({
            "dataset": "small_n10_uncorrelated",
            "summary": {
                "best_value": 20,
                "mean_value": "15.00",
                "worst_value": 10,
                "std_value": "5.00",
                "mean_time": "0.002000s",
                "optimal_rate": "50.0%",
                "feasibility_rate": "100.0%",
            },
            "summary_by_algorithm": {
                "IBWOA-4 Combined": {
                    "best_value": 20, "mean_value": "15.00",
                    "worst_value": 10, "std_value": "5.00",
                    "mean_time": "0.002000s", "mean_time_seconds": 0.002,
                    "optimal_rate": "50.0%", "feasibility_rate": "100.0%",
                    "mean_gap": "4.00%", "runs": 2,
                },
                "IBWOA-10 Best Elitism": {
                    "best_value": 18, "mean_value": "14.00",
                    "worst_value": 10, "std_value": "4.00",
                    "mean_time": "0.001000s", "mean_time_seconds": 0.001,
                    "optimal_rate": "0.0%", "feasibility_rate": "100.0%",
                    "mean_gap": "8.00%", "runs": 2,
                },
            },
            "runs": [
                {
                    "run": index,
                    "variant": variant,
                    "algorithm": variant,
                    "best_value": value,
                    "weight": 5,
                    "capacity": 6,
                    "time": 0.002,
                    "seed": 41 + index,
                    "status": "COMPLETED",
                    "feasible": True,
                    "passed": None,
                    "solution": [1, 0],
                    "selected_items": [0],
                    "metadata": {
                        "population_size": 30,
                        "max_iterations": 100,
                        "two_stage_repair": variant == "IBWOA-4 Combined",
                    },
                }
                for variant, value in (
                    ("IBWOA-4 Combined", 20),
                    ("IBWOA-10 Best Elitism", 18),
                )
                for index in (1, 2)
            ],
            "best_run": {
                "name": "small_n10_uncorrelated",
                "algorithm": "IBWOA-4 Combined",
                "best_value": 20,
                "weight": 5,
                "capacity": 6,
                "time": 0.002,
                "feasible": True,
                "solution": [1, 0],
                "selected_items": [0],
                "seed": 42,
            },
        })

        self.assertEqual(self.window.algorithm_comparison_table.rowCount(), 2)
        self.assertEqual(
            self.window.algorithm_comparison_table.item(0, 1).text(),
            "IBWOA-4 Combined",
        )
        self.assertEqual(self.window.algorithm_result_tabs.count(), 3)
        combined_tab = self.window.algorithm_result_tabs.widget(1)
        text_edits = combined_tab.findChildren(QTextEdit)
        self.assertTrue(any(
            "two_stage_repair: True" in edit.toPlainText()
            for edit in text_edits
        ))
        self.assertEqual(self.window.results_table.rowCount(), 4)
        self.assertEqual(self.window.results_table.columnCount(), 8)

    def test_full_benchmark_table_keeps_datasets_separate(self):
        self.window.set_benchmark_running(True, dataset_count=2)
        self.window.show_full_benchmark_results({
            "dataset_count": 2,
            "runs": [{}, {}, {}, {}],
            "summary": [
                {
                    "dataset": "small-a", "algorithm": "Original Backtracking",
                    "mean_value": 15, "mean_gap": 0.0, "mean_time": 0.001,
                    "optimal_rate": 1.0, "all_feasible": True,
                },
                {
                    "dataset": "small-a", "algorithm": "Binary WOA",
                    "mean_value": 12, "mean_gap": 20.0, "mean_time": 0.002,
                    "optimal_rate": 0.5, "all_feasible": True,
                },
                {
                    "dataset": "small-b", "algorithm": "Original Backtracking",
                    "mean_value": 30, "mean_gap": 0.0, "mean_time": 0.001,
                    "optimal_rate": 1.0, "all_feasible": True,
                },
                {
                    "dataset": "small-b", "algorithm": "Binary WOA",
                    "mean_value": 25, "mean_gap": 16.7, "mean_time": 0.002,
                    "optimal_rate": 0.5, "all_feasible": True,
                },
            ],
        })

        self.assertEqual(self.window.ranking_table.rowCount(), 4)
        self.assertEqual(self.window.ranking_table.item(0, 0).text(), "small-a")
        self.assertEqual(self.window.ranking_table.item(2, 0).text(), "small-b")
        self.assertIn("Completed: 2 datasets", self.window.full_benchmark_status.text())
        self.assertTrue(self.window.full_benchmark_button.isEnabled())
        self.assertTrue(self.window.full_benchmark_progress.isHidden())


if __name__ == "__main__":
    unittest.main()
