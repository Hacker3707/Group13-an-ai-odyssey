from PySide6.QtCore import QThread, Signal


class BacktrackingExperimentWorker(QThread):
    """Chạy các biến thể Backtracking ở luồng nền.

    ``purpose`` cho Controller biết kết quả dùng cho lượt chạy chính của trang
    Algorithms ("experiment") hay chỉ để so sánh trong tab Graphs ("comparison").
    """

    finished_signal = Signal(dict)
    error_signal = Signal(str)

    def __init__(self, model, file_path, variants, timeout=30.0, parent=None, purpose="experiment"):
        super().__init__(parent)
        self.model = model
        self.file_path = file_path
        self.variants = list(variants)
        self.timeout = timeout
        self.purpose = purpose

    def run(self):
        try:
            result = self.model.run_backtracking_experiment(
                self.file_path, self.variants, timeout=self.timeout,
            )
            result["purpose"] = self.purpose
            self.finished_signal.emit(result)
        except Exception as exc:
            self.error_signal.emit(str(exc))
