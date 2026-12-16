import copy

from models.knapsack_model import KnapsackModel
from models.backtracking_worker import BacktrackingWorker
from models.full_benchmark_worker import FullBenchmarkWorker
from models.hybrid_experiment_worker import HybridExperimentWorker
from models.woa_experiment_worker import WOAExperimentWorker
from models.backtracking_experiment_worker import BacktrackingExperimentWorker
from models.preset_manager import BUILTIN_DEFINITIONS, PresetError, PresetStore


class MainController:
    """Điều phối View và Model."""

    # Nhãn hiển thị của Built-in Preset -> tên variant trong Model (giữ cho code cũ).
    BACKTRACKING_TIMEOUT = 30.0
    WOA_VARIANT_NAMES = {label: key for key, label, _ in BUILTIN_DEFINITIONS}

    def __init__(self, view, preset_store=None):
        self.view = view
        self.model = KnapsackModel()
        self.presets = preset_store or PresetStore()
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
        self.load_datasets()
        self.refresh_presets()
        if self.presets.load_warning:
            self.view.set_status(self.presets.load_warning)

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
        self.worker.finished_signal.connect(self.view.show_experiment_results)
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
        )
        self.worker.finished_signal.connect(self.view.show_experiment_results)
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
        self.worker.finished_signal.connect(self.view.show_experiment_results)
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
