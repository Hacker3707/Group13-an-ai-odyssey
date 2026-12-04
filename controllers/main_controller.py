from models.knapsack_model import KnapsackModel
from models.backtracking_worker import BacktrackingWorker


class MainController:
    """Điều phối View và Model."""

    def __init__(self, view):
        self.view = view
        self.model = KnapsackModel()
        self.worker = None

        self.view.run_backtracking_requested.connect(
            self.run_backtracking
        )
        self.view.run_woa_requested.connect(self.run_woa)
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
        # TODO: Kết nối BinaryWOASolver tại đây khi solver đã sẵn sàng.
        self.view.show_woa_not_connected()
