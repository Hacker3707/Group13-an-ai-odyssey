from models.knapsack_model import KnapsackModel
from models.backtracking_worker import BacktrackingWorker
from models.full_benchmark_worker import FullBenchmarkWorker
from models.woa_experiment_worker import WOAExperimentWorker


class MainController:
    """Điều phối View và Model."""

    WOA_VARIANT_NAMES = {
        "Original Binary WOA": "Original Binary WOA",
        "Binary Vector WOA": "Binary Vector WOA",

        "IBWOA-1 · V-shaped": "IBWOA-1 V-shaped",
        "IBWOA-2 · Two-stage Repair": "IBWOA-2 Two-stage Repair",

        "IBWOA-3A · Nonlinear Convergence":
            "IBWOA-3A Nonlinear Convergence",

        "IBWOA-3B · Bit Mutation":
            "IBWOA-3B Bit Mutation",

        "IBWOA-3C · Nonlinear + Mutation":
            "IBWOA-3C Nonlinear + Mutation",

        "IBWOA-4 · Combined": "IBWOA-4 Combined",

        "IBWOA-5 · Repair + Nonlinear + Mutation":
            "IBWOA-5 Repair + Nonlinear + Mutation",

        "IBWOA-6 · Restart": "IBWOA-6 Restart",
        "IBWOA-7 · Local Search": "IBWOA-7 Local Search",
        "IBWOA-8 · Vector Coefficients": "IBWOA-8 Vector Coefficients",

        "IBWOA-9 · Restart + Local Search":
            "IBWOA-9 Restart + Local Search",

        "IBWOA-10 · Best Elitism": "IBWOA-10 Best Elitism",
    }

    def __init__(self, view):
        self.view = view
        self.model = KnapsackModel()
        self.worker = None

        self.view.run_backtracking_requested.connect(
            self.run_backtracking
        )
        self.view.run_woa_requested.connect(self.run_woa)
        self.view.run_full_benchmark_requested.connect(self.run_full_benchmark)
        self.load_datasets()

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

        self.view.set_running(True)
        self.worker = BacktrackingWorker(self.model, file_path, self.view)
        self.worker.finished_signal.connect(self.view.show_result)
        self.worker.error_signal.connect(self.view.show_error)
        self.worker.start()

    def run_woa(self):
        file_path = self.view.selected_dataset_path()
        if not file_path:
            self.view.show_warning("Please select a dataset.")
            return

        selected_variants = self.view.selected_algorithm_variants()
        if not selected_variants:
            self.view.show_warning("Please select at least one algorithm variant.")
            return

        unsupported = [name for name in selected_variants if name not in self.WOA_VARIANT_NAMES]
        if unsupported:
            self.view.show_error(f"Unsupported WOA variant(s): {', '.join(unsupported)}")
            return

        variants = [self.WOA_VARIANT_NAMES[name] for name in selected_variants]
        self.view.set_running(True)
        self.worker = WOAExperimentWorker(
            self.model,
            file_path,
            variants,
            self.view.selected_run_count(),
            self.view.selected_seed(),
            self.view,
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
        )
        self.worker.progress_signal.connect(self.view.update_benchmark_progress)
        self.worker.finished_signal.connect(self.view.show_full_benchmark_results)
        self.worker.error_signal.connect(self.view.show_error)
        self.worker.start()
