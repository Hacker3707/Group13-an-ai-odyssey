from PySide6.QtCore import QThread, Signal


class HybridExperimentWorker(QThread):
    """Run selected hybrid variants in the background and report their results."""

    finished_signal = Signal(dict)
    error_signal = Signal(str)

    def __init__(
        self,
        model,
        file_path,
        variants,
        run_count,
        seed,
        parent=None,
        population_size=30,
        max_iterations=100,
        timeout=30.0,
    ):
        super().__init__(parent)
        self.model = model
        self.file_path = file_path
        self.variants = list(variants)
        self.run_count = run_count
        self.seed = seed
        self.population_size = population_size
        self.max_iterations = max_iterations
        self.timeout = timeout

    def run(self):
        try:
            result = self.model.run_hybrid_experiment(
                self.file_path,
                self.variants,
                run_count=self.run_count,
                seed=self.seed,
                population_size=self.population_size,
                max_iterations=self.max_iterations,
                timeout=self.timeout,
            )
            try:
                path = self.model.save_experiment_record(result)
                result["record_path"] = str(path)
            except OSError as exc:
                result["record_error"] = str(exc)
            self.finished_signal.emit(result)
        except Exception as exc:
            self.error_signal.emit(str(exc))
