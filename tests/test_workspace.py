import csv
import json
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from models import report_builder
from models.experiment_store import ExperimentStore
from models.knapsack_model import KnapsackModel
from models.preset_manager import BUILTIN_PRESETS

DATASETS = Path(__file__).resolve().parents[1] / "data" / "datasets"
SMALL = DATASETS / "small_n10_uncorrelated.json"
MEDIUM = DATASETS / "knapsack_n25_uncorrelated.json"


def builtin(code):
    return next(p for p in BUILTIN_PRESETS if p.code == code)


def combined_result(path=SMALL):
    return KnapsackModel().run_combined_experiment(
        path, presets=[builtin("BWOA"), builtin("IBWOA-9")],
        backtracking_variants=["Branch and Bound"], hybrid_variants=["Hybrid-1 Sequential"],
        run_count=2, seed=3, population_size=6, max_iterations=5,
    )


class TestCombinedExperiment(unittest.TestCase):
    def test_families_run_together_on_one_dataset(self):
        result = combined_result()
        experiment = result["experiment"]
        self.assertEqual(experiment["family"], "Combined")
        self.assertEqual(experiment["families"], ["WOA", "Backtracking", "Hybrid Backtracking + WOA"])
        self.assertEqual(list(result["summary_by_algorithm"]), [
            "Original Binary WOA", "IBWOA-9 Restart + Local Search", "Branch and Bound", "Hybrid-1 Sequential",
        ])
        counts = {}
        for run in result["runs"]:
            counts[run["variant"]] = counts.get(run["variant"], 0) + 1
        self.assertEqual(counts["Branch and Bound"], 1)
        self.assertEqual(counts["IBWOA-9 Restart + Local Search"], 2)
        woa_seeds = [r["seed"] for r in result["runs"] if r["variant"] == "Original Binary WOA"]
        self.assertEqual(woa_seeds, [3, 4])
        self.assertEqual(experiment["selection"]["backtracking"], ["Branch and Bound"])
        self.assertEqual(result["summary_by_algorithm"]["Branch and Bound"]["preset_kind"], "backtracking")

    def test_single_family_returns_that_family_result(self):
        result = KnapsackModel().run_combined_experiment(SMALL, backtracking_variants=["Branch and Bound"])
        self.assertEqual(result["experiment"]["family"], "Backtracking")

    def test_nothing_selected_is_rejected(self):
        with self.assertRaises(ValueError):
            KnapsackModel().run_combined_experiment(SMALL)


class TestExperimentStore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_save_reload_summarize_delete(self):
        store = ExperimentStore(self.dir)
        result = combined_result()
        path = store.save(result)
        reloaded = ExperimentStore(self.dir)
        summary = reloaded.summaries()[0]
        self.assertEqual(summary["path"], str(path))
        self.assertEqual(summary["family_short"], "Combined")
        self.assertEqual(summary["dataset"], "small_n10_uncorrelated")
        self.assertEqual(summary["reference"], 275)
        rows = reloaded.all_run_rows()
        self.assertEqual(len(rows), len(result["runs"]))
        self.assertEqual({r["family"] for r in rows}, {"WOA", "Backtracking", "Hybrid"})
        self.assertEqual(reloaded.delete([str(path)]), 1)
        self.assertFalse(path.exists())
        self.assertEqual(reloaded.summaries(), [])

    def test_old_records_and_broken_files(self):
        old = KnapsackModel().run_woa_experiment(
            SMALL, presets=[builtin("BWOA")], run_count=1, seed=0, population_size=4, max_iterations=2,
        )
        old["experiment"].pop("family")
        for run in old["runs"]:
            run.pop("family")
        (self.dir / "EXP-old.json").write_text(json.dumps(old), encoding="utf-8")
        (self.dir / "broken.json").write_text("{", encoding="utf-8")
        store = ExperimentStore(self.dir)
        self.assertEqual(store.summaries()[0]["family"], "WOA")
        self.assertEqual(len(store.load_errors), 1)


class TestReports(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.store = ExperimentStore(Path(cls.tmp.name) / "logs")
        cls.store.save(combined_result())
        cls.records = cls.store.records()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_summary_rows_use_reference_optimum(self):
        rows = report_builder.summary_rows(self.records)
        bnb = next(r for r in rows if r["algorithm"] == "Branch and Bound")
        self.assertEqual((bnb["best"], bnb["mean_gap"], bnb["optimal_rate"]), (275, 0.0, 100.0))
        self.assertEqual(len(rows), 4)

    def test_csv_export_writes_summary_and_runs(self):
        path = Path(self.tmp.name) / "report.csv"
        written = report_builder.export_csv(path, self.records)
        self.assertEqual([p.name for p in written], ["report.csv", "report_runs.csv"])
        with open(written[1], encoding="utf-8-sig") as file:
            runs = list(csv.DictReader(file))
        self.assertEqual(len(runs), sum(len(r["runs"]) for _, r in self.records))

    def test_pdf_export(self):
        path = Path(self.tmp.name) / "report.pdf"
        report_builder.export_pdf(path, self.records, scope_label="test")
        self.assertTrue(path.read_bytes().startswith(b"%PDF"))

    def test_excel_export_or_clear_message(self):
        path = Path(self.tmp.name) / "report.xlsx"
        try:
            report_builder.export_excel(path, self.records)
        except report_builder.ReportError as exc:
            self.assertIn("openpyxl", str(exc))
        else:
            self.assertGreater(path.stat().st_size, 0)

    def test_empty_scope_is_reported(self):
        with self.assertRaises(report_builder.ReportError):
            report_builder.export_csv(Path(self.tmp.name) / "x.csv", [])


class TestWorkspaceUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        from controllers.main_controller import MainController
        from models.preset_manager import PresetStore
        from views.main_window import MainWindow
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.window = MainWindow()
        self.controller = MainController(self.window, PresetStore(root / "p.json"), ExperimentStore(root / "logs"))
        index = self.window.dataset_combo.findText("small_n10_uncorrelated")
        self.window.dataset_combo.setCurrentIndex(index)
        self.window.runs_spin.setValue(2)
        self.window.population_size_spin.setValue(6)
        self.window.max_iterations_spin.setValue(5)

    def tearDown(self):
        self.tmp.cleanup()

    def _tick_backtracking(self, *names):
        from PySide6.QtCore import Qt
        self.window.algorithm_family_combo.setCurrentText("Backtracking")
        for i in range(self.window.variant_list.count()):
            item = self.window.variant_list.item(i)
            if item.text() in names:
                item.setCheckState(Qt.CheckState.Checked)

    def _run_combined(self):
        self.controller.run_combined()
        self.controller.worker.wait()
        self.app.processEvents()

    def test_other_family_selection_is_shown_and_kept(self):
        self._tick_backtracking("Original Backtracking", "Branch and Bound")
        self.window.algorithm_family_combo.setCurrentText("WOA")
        self.window.preset_panel.set_checked(["Original Binary WOA", "IBWOA-1 V-shaped"])
        label = self.window.other_families_label
        self.assertFalse(label.isHidden())
        self.assertIn("Backtracking:</b> Original BT, Branch &amp; Bound", label.text())
        self.assertEqual(self.window.run_button.text(), "Run Experiment (2 WOA + 2 Backtracking)")
        self.assertTrue(self.window.is_combined_run())

        self.window.algorithm_family_combo.setCurrentText("Backtracking")
        self.assertIn("WOA:</b> BWOA, IBWOA-1", label.text())
        self.assertEqual(self.window.selected_backtracking_variants(), ["Original Backtracking", "Branch and Bound"])

        self.window._clear_other_families()
        self.assertTrue(label.isHidden())
        self.assertEqual(self.window.selected_preset_ids(), [])
        self.assertEqual(self.window.run_button.text(), "Run Backtracking Experiment")

    def test_combined_run_is_saved_and_listed_everywhere(self):
        self._tick_backtracking("Branch and Bound")
        self.window.algorithm_family_combo.setCurrentText("WOA")
        self.window.preset_panel.set_checked(["Original Binary WOA"])
        self._run_combined()
        self.assertEqual(self.window.algorithm_comparison_table.rowCount(), 2)
        self.assertEqual(self.window.experiments_table.rowCount(), 1)
        self.assertEqual(self.window.global_history_table.rowCount(), 3)
        self.assertEqual(self.window.graph_panel.visible_backtracking(), ["Branch and Bound"])
        self.assertEqual(self.window.reports_view.preview.rowCount(), 2)
        self.assertEqual(len(list(Path(self.tmp.name, "logs").glob("*.json"))), 1)

    def test_reuse_open_and_delete(self):
        self._tick_backtracking("Branch and Bound")
        self.window.algorithm_family_combo.setCurrentText("WOA")
        self.window.preset_panel.set_checked(["IBWOA-9 Restart + Local Search"])
        self.window.seed_spin.setValue(77)
        self._run_combined()
        path = self.controller.experiments.summaries()[0]["path"]

        self.window._clear_other_families()
        self.window.preset_panel.set_all_checked(False)
        self.window.seed_spin.setValue(1)
        self.controller.reuse_experiment(path)
        self.assertEqual(self.window.seed_spin.value(), 77)
        self.assertEqual(self.window.selected_preset_ids(), ["IBWOA-9 Restart + Local Search"])
        self.assertEqual(self.window.selected_backtracking_variants(), ["Branch and Bound"])

        self.window.algorithm_comparison_table.setRowCount(0)
        self.controller.open_experiment(path)
        self.assertEqual(self.window.algorithm_comparison_table.rowCount(), 2)

        self.controller.delete_experiments([path])
        self.assertEqual(self.window.experiments_table.rowCount(), 0)
        self.assertEqual(self.window.global_history_table.rowCount(), 0)

    def test_history_filter_and_export(self):
        self._tick_backtracking("Branch and Bound", "Original Backtracking")
        self._run_combined()
        history = self.window.history_view
        history.search.setText("branch")
        self.assertEqual(len(history.visible_rows()), 1)
        out = Path(self.tmp.name) / "history.csv"
        self.controller.export_history(str(out), history.visible_rows())
        with open(out, encoding="utf-8-sig") as file:
            self.assertEqual(len(list(csv.DictReader(file))), 1)

    def test_report_scopes(self):
        self._tick_backtracking("Branch and Bound")
        self._run_combined()
        reports = self.window.reports_view
        reports.scope_combo.setCurrentText("Selected dataset")
        self.assertEqual(reports.preview.rowCount(), 1)
        reports.scope_combo.setCurrentText("All experiments")
        self.assertEqual(reports.preview.rowCount(), 1)
        out = Path(self.tmp.name) / "r.csv"
        self.controller.generate_report(str(out))
        self.assertTrue(out.exists())


if __name__ == "__main__":
    unittest.main()
