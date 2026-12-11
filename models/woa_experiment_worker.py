from PySide6.QtCore import QThread, Signal


class WOAExperimentWorker(QThread):
    """Run a WOA experiment in the background and report its result to the UI."""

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
    ):
        super().__init__(parent)
        self.model = model
        self.file_path = file_path
        self.variants = variants
        self.run_count = run_count
        self.seed = seed

    def run(self):
        try:
            result = self.model.run_woa_experiment(
                self.file_path,
                self.variants,
                run_count=self.run_count,
                seed=self.seed,
            )
            self.finished_signal.emit(result)
        except Exception as exc:
            self.error_signal.emit(str(exc))
