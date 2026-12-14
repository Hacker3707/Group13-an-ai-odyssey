from PySide6.QtCore import QThread, Signal


class WOAExperimentWorker(QThread):
    """Run a WOA experiment in the background and report its result to the UI."""

    finished_signal = Signal(dict)
    error_signal = Signal(str)

    def __init__(
        self,
        model,
        file_path,
        presets,
        run_count,
        seed,
        parent=None,
        save_record=True,
        population_size=30,
        max_iterations=100,
    ):
        super().__init__(parent)
        self.model = model
        self.file_path = file_path
        # Danh sách Preset (built-in hoặc custom) đã được chọn khi bấm Run.
        self.presets = list(presets)
        self.run_count = run_count
        self.seed = seed
        self.save_record = save_record
        self.population_size = population_size
        self.max_iterations = max_iterations

    def run(self):
        try:
            result = self.model.run_woa_experiment(
                self.file_path,
                presets=self.presets,
                run_count=self.run_count,
                seed=self.seed,
                population_size=self.population_size,
                max_iterations=self.max_iterations,
            )
            if self.save_record:
                try:
                    path = self.model.save_experiment_record(result)
                    result["record_path"] = str(path)
                except OSError as exc:
                    result["record_error"] = str(exc)
            self.finished_signal.emit(result)
        except Exception as exc:
            self.error_signal.emit(str(exc))
