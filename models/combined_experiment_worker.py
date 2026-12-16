from PySide6.QtCore import QThread, Signal


class CombinedExperimentWorker(QThread):
    """Chạy chung WOA, Backtracking và Hybrid trên cùng dataset ở luồng nền."""

    finished_signal = Signal(dict)
    error_signal = Signal(str)

    def __init__(self, model, file_path, parent=None, **options):
        super().__init__(parent)
        self.model = model
        self.file_path = file_path
        self.options = options

    def run(self):
        try:
            result = self.model.run_combined_experiment(self.file_path, **self.options)
            self.finished_signal.emit(result)
        except Exception as exc:
            self.error_signal.emit(str(exc))
