import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from models.knapsack_model import KnapsackModel
from models.preset_manager import BUILTIN_PRESETS

DATASETS = Path(__file__).resolve().parents[1] / "data" / "datasets"
SMALL = DATASETS / "small_n10_uncorrelated.json"
MEDIUM = DATASETS / "knapsack_n50_uncorrelated.json"


def builtin(code):
    return next(p for p in BUILTIN_PRESETS if p.code == code)


class TestBacktrackingExperiment(unittest.TestCase):
    def setUp(self):
        self.model = KnapsackModel()

    def test_runs_every_selected_variant_once(self):
        result = self.model.run_backtracking_experiment(
            SMALL, ["Original Backtracking", "Branch and Bound"], timeout=10,
        )
        self.assertEqual([r["variant"] for r in result["runs"]], ["Original Backtracking", "Branch and Bound"])
        for run in result["runs"]:
            self.assertEqual(run["best_value"], 275)
            self.assertTrue(run["exact"])
            self.assertTrue(run["passed"])
            self.assertEqual(run["family"], "Backtracking")
        self.assertEqual(result["experiment"]["family"], "Backtracking")
        self.assertEqual(result["summary_by_algorithm"]["Branch and Bound"]["optimal_rate"], "100.0%")

    def test_timeout_is_not_reported_as_proven_optimum(self):
        result = self.model.run_backtracking_experiment(
            MEDIUM, ["Original Backtracking", "Branch and Bound"], timeout=0.3,
        )
        original, bnb = result["runs"]
        self.assertTrue(original["timed_out"])
        self.assertFalse(original["exact"])
        self.assertIsNone(original["passed"])
        self.assertEqual(original["status"], "TIMEOUT")
        self.assertTrue(bnb["exact"])
        self.assertGreaterEqual(bnb["best_value"], original["best_value"])

    def test_unknown_variant_is_rejected(self):
        with self.assertRaises(ValueError):
            self.model.run_backtracking_experiment(SMALL, ["Magic Backtracking"])
        with self.assertRaises(ValueError):
            self.model.run_backtracking_experiment(SMALL, [])

    def test_woa_runs_are_tagged_with_family(self):
        result = self.model.run_woa_experiment(
            SMALL, presets=[builtin("BWOA")], run_count=1, seed=0, population_size=4, max_iterations=2,
        )
        self.assertEqual(result["runs"][0]["family"], "WOA")
        self.assertEqual(result["experiment"]["family"], "WOA")


class TestGraphPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])
        model = KnapsackModel()
        codes = ["BWOA", "IBWOA-1", "IBWOA-2", "IBWOA-3A", "IBWOA-3B", "IBWOA-3C",
                 "IBWOA-4", "IBWOA-5", "IBWOA-9", "IBWOA-10"]
        cls.woa = model.run_woa_experiment(
            MEDIUM, presets=[builtin(c) for c in codes], run_count=2, seed=0,
            population_size=6, max_iterations=5,
        )
        cls.bt = model.run_backtracking_experiment(
            MEDIUM, ["Original Backtracking", "Branch and Bound"], timeout=0.3,
        )

    def setUp(self):
        from views.graph_panel import GraphPanel
        self.panel = GraphPanel()

    def test_draws_every_chart_after_an_experiment(self):
        self.panel.set_experiment(self.woa)
        self.assertEqual(len(self.panel.visible_woa()), 8)
        for index in range(self.panel.chart_combo.count()):
            self.panel.chart_combo.setCurrentIndex(index)
            ax = self.panel.figure.axes[0]
            self.assertTrue(ax.has_data(), self.panel.chart_combo.currentText())

    def test_series_limit_and_stable_colours(self):
        from PySide6.QtCore import Qt
        self.panel.set_experiment(self.woa)
        colours = dict(self.panel._colors)
        items = {self.panel.series_list.item(i).data(Qt.ItemDataRole.UserRole): self.panel.series_list.item(i)
                 for i in range(self.panel.series_list.count())}
        hidden = [v for v in items if v not in self.panel.visible_woa()]
        items[hidden[0]].setCheckState(Qt.CheckState.Checked)
        self.assertEqual(len(self.panel.visible_woa()), 8)
        self.assertNotIn(hidden[0], self.panel.visible_woa())

        first = self.panel.visible_woa()[0]
        items[first].setCheckState(Qt.CheckState.Unchecked)
        items[hidden[0]].setCheckState(Qt.CheckState.Checked)
        self.assertIn(hidden[0], self.panel.visible_woa())
        for variant, colour in colours.items():
            if variant != first:
                self.assertEqual(self.panel._colors[variant], colour)
        visible_colours = [self.panel._colors[v] for v in self.panel.visible_woa()]
        self.assertEqual(len(set(visible_colours)), len(visible_colours))

    def test_backtracking_comparison_switch(self):
        self.panel.set_experiment(self.woa)
        self.assertEqual(self.panel.reference(), (None, None))
        self.assertEqual(self.panel._metric(), "value")

        self.panel.add_backtracking(self.bt)
        self.assertTrue(self.panel.compare_switch.isChecked())
        self.assertEqual(self.panel.visible_backtracking(), ["Original Backtracking", "Branch and Bound"])
        bnb = next(r for r in self.bt["runs"] if r["variant"] == "Branch and Bound")
        self.assertEqual(self.panel.reference(), (bnb["best_value"], "exact Backtracking result"))
        self.assertEqual(self.panel._metric(), "gap")

        self.panel.compare_switch.setChecked(False)
        self.assertEqual(self.panel.visible_backtracking(), [])

    def test_only_missing_variants_are_requested(self):
        requests = []
        self.panel.backtracking_requested.connect(lambda path, variants, timeout: requests.append(variants))
        self.panel.set_experiment(self.woa)
        self.panel.add_backtracking(self.bt)
        for variant, check in self.panel.bt_checks.items():
            check.setChecked(True)
        self.panel._update_bt_status()
        self.panel._request_backtracking()
        self.assertEqual(requests, [["Backtracking + Branch Ordering", "Backtracking + Bound-based Pruning"]])

    def test_backtracking_experiment_is_drawn_without_switch(self):
        self.panel.set_experiment(self.bt)
        self.assertFalse(self.panel.compare_switch.isChecked())
        self.assertEqual(len(self.panel.visible_backtracking()), 2)

    def test_save_png(self):
        self.panel.set_experiment(self.woa)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "chart.png"
            self.panel.save_png(path)
            self.assertGreater(path.stat().st_size, 1000)


class TestBacktrackingFromAlgorithmsPage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def test_selected_backtracking_variants_are_run_and_graphed(self):
        from PySide6.QtCore import Qt
        from controllers.main_controller import MainController
        from models.preset_manager import PresetStore
        from views.main_window import MainWindow

        with tempfile.TemporaryDirectory() as tmp:
            window = MainWindow()
            from models.experiment_store import ExperimentStore
            controller = MainController(window, PresetStore(Path(tmp) / "p.json"),
                                        ExperimentStore(Path(tmp) / "logs"))
            window.algorithm_family_combo.setCurrentText("Backtracking")
            window.dataset_combo.setCurrentIndex(window.dataset_combo.findData(str(SMALL)))
            if window.dataset_combo.currentData() != str(SMALL):
                window.dataset_combo.setCurrentIndex(window.dataset_combo.findText("small_n10_uncorrelated"))
            for i in range(window.variant_list.count()):
                window.variant_list.item(i).setCheckState(Qt.CheckState.Checked)
            controller.run_backtracking()
            controller.worker.wait()
            self.app.processEvents()
            self.assertEqual(window.algorithm_comparison_table.rowCount(), 4)
            self.assertEqual(len(window.graph_panel.visible_backtracking()), 4)


if __name__ == "__main__":
    unittest.main()


class TestWheelGuard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def _wheel(self, widget):
        from PySide6.QtCore import QPoint, QPointF, Qt
        from PySide6.QtGui import QWheelEvent
        event = QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPoint(0, 0), QPoint(0, -120),
                            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                            Qt.ScrollPhase.NoScrollPhase, False)
        self.app.sendEvent(widget, event)
        self.app.processEvents()

    def test_scrolling_over_inputs_scrolls_the_page_instead(self):
        from views.main_window import MainWindow
        window = MainWindow(); window.resize(1200, 700); window.show(); window.navigate("algorithms")
        self.app.processEvents()
        bar = window.algorithms_page.verticalScrollBar()
        seed, runs, before = window.seed_spin.value(), window.runs_spin.value(), bar.value()
        self._wheel(window.seed_spin)
        self._wheel(window.runs_spin)
        self.assertEqual((window.seed_spin.value(), window.runs_spin.value()), (seed, runs))
        self.assertGreater(bar.value(), before)

    def test_ampersand_is_shown_literally(self):
        from views.graph_panel import GraphPanel
        panel = GraphPanel()
        self.assertEqual(panel.bt_checks["Branch and Bound"].text(), "Branch && Bound")
