from pathlib import Path

from PySide6.QtCore import QThread, Signal


class FullBenchmarkWorker(QThread):
    """Run the standard benchmark over all selected datasets in the background."""

    progress_signal = Signal(int, int, str)
    finished_signal = Signal(dict)
    error_signal = Signal(str)

    def __init__(
        self,
        model,
        dataset_paths,
        runs,
        seed,
        parent=None,
        population_size=30,
        max_iterations=100,
    ):
        super().__init__(parent)
        self.model = model
        self.dataset_paths = list(dataset_paths)
        self.runs = runs
        self.seed = seed
        self.population_size = population_size
        self.max_iterations = max_iterations

    def run(self):
        try:
            all_runs = []
            all_summaries = []
            total = len(self.dataset_paths)
            for index, path in enumerate(self.dataset_paths, start=1):
                result = self.model.run_standard_benchmark(
                    [path],
                    runs=self.runs,
                    seed=self.seed,
                    population_size=self.population_size,
                    max_iterations=self.max_iterations,
                )
                all_runs.extend(result["runs"])
                all_summaries.extend(result["summary"])
                self.progress_signal.emit(
                    index,
                    total,
                    Path(path).stem,
                )
            self.finished_signal.emit({
                "runs": all_runs,
                "summary": all_summaries,
                "dataset_count": total,
                "run_count": self.runs,
                "base_seed": self.seed,
                "population_size": self.population_size,
                "max_iterations": self.max_iterations,
            })
        except Exception as exc:
            self.error_signal.emit(str(exc))
