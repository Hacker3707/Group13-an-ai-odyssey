from PySide6.QtCore import QThread, Signal


class BacktrackingWorker(QThread):
    """Chạy model ở luồng nền để giao diện không bị treo."""

    finished_signal = Signal(dict)
    error_signal = Signal(str)

    def __init__(self, model, file_path, parent=None):
        super().__init__(parent)
        self.model = model
        self.file_path = file_path

    def run(self):
        try:
            result = self.model.run_backtracking(self.file_path)
            self.finished_signal.emit(result)
        except Exception as exc:
            self.error_signal.emit(str(exc))
