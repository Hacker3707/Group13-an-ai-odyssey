import copy

from models.knapsack_model import KnapsackModel
from models.backtracking_worker import BacktrackingWorker
from models.full_benchmark_worker import FullBenchmarkWorker
from models.hybrid_experiment_worker import HybridExperimentWorker
from models.woa_experiment_worker import WOAExperimentWorker
from models.backtracking_experiment_worker import BacktrackingExperimentWorker
from models.combined_experiment_worker import CombinedExperimentWorker
from models.experiment_store import ExperimentStore
from models.preset_manager import BUILTIN_DEFINITIONS, PresetError, PresetStore
from models import report_builder


class MainController:
    """Điều phối View và Model."""

    # Nhãn hiển thị của Built-in Preset -> tên variant trong Model (giữ cho code cũ).
    BACKTRACKING_TIMEOUT = 30.0
    WOA_VARIANT_NAMES = {label: key for key, label, _ in BUILTIN_DEFINITIONS}

    HYBRID_TIMEOUT = 30.0

    def __init__(self, view, preset_store=None, experiment_store=None):
        self.view = view
        self.model = KnapsackModel()
        self.presets = preset_store or PresetStore()
        self.experiments = experiment_store or ExperimentStore()
        self.worker = None
        self.graph_worker = None

        self.view.run_backtracking_requested.connect(
            self.run_backtracking
        )
        self.view.run_woa_requested.connect(self.run_woa)
        self.view.run_hybrid_requested.connect(self.run_hybrid)
        self.view.run_full_benchmark_requested.connect(self.run_full_benchmark)
        self.view.preset_save_requested.connect(self.save_preset)
        self.view.preset_delete_requested.connect(self.delete_preset)
        self.view.graph_backtracking_requested.connect(self.run_graph_backtracking)
        self.view.run_combined_requested.connect(self.run_combined)
        pages = (self.view.experiments_view, self.view.history_view, self.view.reports_view)
        pages[0].open_requested.connect(self.open_experiment)
        pages[0].reuse_requested.connect(self.reuse_experiment)
        pages[0].delete_requested.connect(self.delete_experiments)
        pages[0].refresh_requested.connect(self.reload_experiments)
        pages[0].selection_changed.connect(self._sync_report_selection)
        pages[1].open_requested.connect(self.open_experiment)
        pages[1].export_requested.connect(self.export_history)
        pages[1].delete_requested.connect(self.delete_experiments)
        pages[2].preview_requested.connect(self.preview_report)
        pages[2].generate_requested.connect(self.generate_report)
        self.load_datasets()
        self.refresh_presets()
        self.refresh_experiments()
        if self.presets.load_warning:
            self.view.set_status(self.presets.load_warning)

    # ---------- experiments, history, reports ----------
    def refresh_experiments(self):
        note = ""
        if self.experiments.load_errors:
            note = "Skipped unreadable files: " + "; ".join(self.experiments.load_errors)
        self.view.set_experiment_records(
            self.experiments.summaries(),
            self.experiments.all_run_rows(),
            self.experiments.datasets(),
            note,
        )

    def reload_experiments(self):
        self.experiments.reload()
        self.refresh_experiments()
        self.view.set_status("Experiment list reloaded from data/experiment_logs.")

    def on_experiment_finished(self, result):
        """Lưu mọi experiment (mọi family) rồi hiển thị và cập nhật các trang."""
        try:
            self.experiments.save(result)
        except OSError as exc:
            result["record_error"] = str(exc)
        self.view.show_experiment_results(result)
        self.refresh_experiments()
        if result.get("record_path"):
            self.view.experiments_view.select_path(result["record_path"])

    def open_experiment(self, path):
        try:
            record = self.experiments.load(path)
        except KeyError:
            self.view.show_warning("This experiment is no longer available. Press Refresh.")
            return
        self.view.show_experiment_results(record)
        experiment_id = record.get("experiment", {}).get("experiment_id", "experiment")
        self.view.set_status(f"Showing saved results of {experiment_id}.")

    def configuration_of(self, record):
        experiment = record.get("experiment", {})
        selection = experiment.get("selection", {})
        family = experiment.get("family", "WOA")
        woa, backtracking, hybrid = [], [], []
        if selection:
            woa, backtracking, hybrid = (
                selection.get("woa_presets", []), selection.get("backtracking", []), selection.get("hybrid", []),
            )
        else:
            for entry in experiment.get("presets", []):
                kind = entry.get("preset_kind")
                if kind == "backtracking":
                    backtracking.append(entry["preset_name"])
                elif kind == "hybrid":
                    hybrid.append(entry["preset_name"])
                elif entry.get("preset_id"):
                    woa.append(entry["preset_id"])
        known = {preset.id for preset in self.presets.all_presets()}
        missing = [pid for pid in woa if pid not in known]
        return {
            "family": family,
            "dataset": experiment.get("dataset"),
            "dataset_path": experiment.get("dataset_path"),
            "run_count": experiment.get("run_count"),
            "seed": experiment.get("base_seed"),
            "population_size": experiment.get("population_size") or experiment.get("builtin_population_size"),
            "max_iterations": experiment.get("max_iterations") or experiment.get("builtin_max_iterations"),
            "woa_presets": [pid for pid in woa if pid in known],
            "backtracking": backtracking,
            "hybrid": hybrid,
        }, missing

    def reuse_experiment(self, path):
        try:
            record = self.experiments.load(path)
        except KeyError:
            self.view.show_warning("This experiment is no longer available. Press Refresh.")
            return
        config, missing = self.configuration_of(record)
        self.view.apply_configuration(config)
        message = "Configuration loaded. Press Run to repeat the experiment."
        if missing:
            message += f" Skipped deleted custom preset(s): {', '.join(missing)}."
        self.view.set_status(message)

    def delete_experiments(self, paths):
        removed = self.experiments.delete(paths)
        self.refresh_experiments()
        self.view.set_status(f"Deleted {removed} experiment(s).")

    def export_history(self, path, rows):
        try:
            report_builder.write_csv(path, rows, report_builder.RUN_COLUMNS)
        except OSError as exc:
            self.view.show_error(f"Could not write {path}: {exc}")
            return
        self.view.set_status(f"Exported {len(rows)} run(s) to {path}.")

    def _sync_report_selection(self):
        paths = self.view.experiments_view.selected_paths()
        if len(paths) == 1:
            self.view.reports_view.select_experiment(paths[0])

    def records_in_scope(self):
        kind, value = self.view.reports_view.scope()
        records = self.experiments.records()
        if kind == "experiment":
            return [(p, r) for p, r in records if p == value]
        if kind == "dataset":
            return [(p, r) for p, r in records
                    if ExperimentStore.summarize(r, p)["dataset"] == value]
        return records

    def preview_report(self):
        self.view.reports_view.set_preview(report_builder.summary_rows(self.records_in_scope()))

    def generate_report(self, path):
        page = self.view.reports_view
        fmt = page.format_combo.currentText()
        try:
            written = report_builder.EXPORTERS[fmt](
                path, self.records_in_scope(),
                include_runs=page.include_runs.isChecked(), scope_label=page.scope_label(),
            )
        except report_builder.ReportError as exc:
            self.view.show_warning(str(exc))
            return
        except OSError as exc:
            self.view.show_error(f"Could not write the report: {exc}")
            return
        self.view.set_status("Report saved: " + ", ".join(str(p) for p in written))
        page.hint.setText("Saved: " + ", ".join(str(p) for p in written))

    # ---------- presets ----------
    def refresh_presets(self):
        self.view.set_presets(self.presets.all_presets(), self.presets.usage_map())

    def save_preset(self, payload):
        try:
            if payload.get("mode") == "update":
                preset = self.presets.update(
                    payload["preset_id"], payload["name"],
                    payload["mechanisms"], payload["parameters"],
                )
                message = f"Updated custom preset '{preset.name}'."
            else:
                preset = self.presets.create(
                    payload["name"], payload["mechanisms"], payload["parameters"],
                    base_preset=payload.get("base_preset"),
                )
                message = f"Saved custom preset '{preset.name}'."
        except (PresetError, OSError) as exc:
            self.view.show_warning(str(exc))
            return
        self.refresh_presets()
        self.view.preset_panel.finish_edit(preset.id)
        self.view.set_status(message)

    def delete_preset(self, preset_id):
        try:
            name = self.presets.get(preset_id).name
            self.presets.delete(preset_id)
        except (PresetError, OSError) as exc:
            self.view.show_warning(str(exc))
            return
        self.refresh_presets()
        self.view.set_status(f"Deleted custom preset '{name}'.")

    def load_datasets(self):
        dataset_paths = self.model.list_datasets()
        self.view.set_datasets(dataset_paths)
        if not dataset_paths:
            self.view.status_label.setText(
                "No dataset found in data/datasets/"
            )

    def run_backtracking(self):
        file_path = self.view.selected_dataset_path()
        if not file_path:
            self.view.show_warning("Please select a dataset.")
            return
        variants = self.view.selected_algorithm_variants()
        if not variants:
            self.view.show_warning("Please select at least one Backtracking variant.")
            return

        self.view.set_running(True)
        self.worker = BacktrackingExperimentWorker(
            self.model, file_path, variants, timeout=self.BACKTRACKING_TIMEOUT, parent=self.view,
        )
        self.worker.finished_signal.connect(self.on_experiment_finished)
        self.worker.error_signal.connect(self.view.show_error)
        self.worker.start()

    def run_graph_backtracking(self, file_path, variants, timeout):
        """Chạy Backtracking trên dataset đang vẽ để so sánh trong tab Graphs."""
        if self.graph_worker is not None and self.graph_worker.isRunning():
            self.view.graph_panel.show_backtracking_error("a comparison run is already in progress.")
            return
        self.graph_worker = BacktrackingExperimentWorker(
            self.model, file_path, variants, timeout=timeout, parent=self.view, purpose="comparison",
        )
        self.graph_worker.finished_signal.connect(self.view.graph_panel.add_backtracking)
        self.graph_worker.error_signal.connect(self.view.graph_panel.show_backtracking_error)
        self.graph_worker.start()

    def run_woa(self):
        file_path = self.view.selected_dataset_path()
        if not file_path:
            self.view.show_warning("Please select a dataset.")
            return

        preset_ids = self.view.selected_preset_ids()
        if not preset_ids:
            self.view.show_warning("Please select at least one preset.")
            return
        try:
            # Bản sao tại thời điểm bấm Run: sửa/xóa preset trong lúc chạy không ảnh hưởng.
            presets = [copy.deepcopy(self.presets.get(pid)) for pid in preset_ids]
        except PresetError as exc:
            self.view.show_error(str(exc))
            return

        self.view.set_running(True)
        self.worker = WOAExperimentWorker(
            self.model,
            file_path,
            presets,
            self.view.selected_run_count(),
            self.view.selected_seed(),
            self.view,
            population_size=self.view.selected_population_size(),
            max_iterations=self.view.selected_max_iterations(),
            save_record=False,
        )
        self.worker.finished_signal.connect(self.on_experiment_finished)
        self.worker.error_signal.connect(self.view.show_error)
        self.worker.start()

    def run_hybrid(self):
        file_path = self.view.selected_dataset_path()
        if not file_path:
            self.view.show_warning("Please select a dataset.")
            return
        variants = self.view.selected_algorithm_variants()
        if not variants:
            self.view.show_warning("Please select at least one Hybrid variant.")
            return

        self.view.set_running(True)
        self.worker = HybridExperimentWorker(
            self.model,
            file_path,
            variants,
            self.view.selected_run_count(),
            self.view.selected_seed(),
            self.view,
            population_size=self.view.selected_population_size(),
            max_iterations=self.view.selected_max_iterations(),
        )
        self.worker.finished_signal.connect(self.on_experiment_finished)
        self.worker.error_signal.connect(self.view.show_error)
        self.worker.start()

    def run_combined(self):
        """Chạy chung mọi family đang có lựa chọn trên cùng dataset."""
        file_path = self.view.selected_dataset_path()
        if not file_path:
            self.view.show_warning("Please select a dataset.")
            return
        try:
            presets = [copy.deepcopy(self.presets.get(pid)) for pid in self.view.selected_preset_ids()]
        except PresetError as exc:
            self.view.show_error(str(exc))
            return
        backtracking = self.view.selected_backtracking_variants()
        hybrid = self.view.selected_hybrid_variants()
        if not (presets or backtracking or hybrid):
            self.view.show_warning("Please select at least one algorithm variant.")
            return

        self.view.set_running(True)
        self.worker = CombinedExperimentWorker(
            self.model,
            file_path,
            presets=presets,
            backtracking_variants=backtracking,
            hybrid_variants=hybrid,
            run_count=self.view.selected_run_count(),
            seed=self.view.selected_seed(),
            population_size=self.view.selected_population_size(),
            max_iterations=self.view.selected_max_iterations(),
            backtracking_timeout=self.BACKTRACKING_TIMEOUT,
            hybrid_timeout=self.HYBRID_TIMEOUT,
            parent=self.view,
        )
        self.worker.finished_signal.connect(self.on_experiment_finished)
        self.worker.error_signal.connect(self.view.show_error)
        self.worker.start()

    def run_full_benchmark(self):
        dataset_paths = self.model.list_standard_benchmark_datasets()
        if not dataset_paths:
            self.view.show_error("No datasets found for the standard benchmark.")
            return

        run_count = self.view.selected_run_count()
        if not self.view.confirm_full_benchmark(len(dataset_paths), run_count):
            return

        self.view.set_benchmark_running(True, len(dataset_paths))
        self.worker = FullBenchmarkWorker(
            self.model,
            dataset_paths,
            run_count,
            self.view.selected_seed(),
            self.view,
            population_size=self.view.selected_population_size(),
            max_iterations=self.view.selected_max_iterations(),
        )
        self.worker.progress_signal.connect(self.view.update_benchmark_progress)
        self.worker.finished_signal.connect(self.view.show_full_benchmark_results)
        self.worker.error_signal.connect(self.view.show_error)
        self.worker.start()
